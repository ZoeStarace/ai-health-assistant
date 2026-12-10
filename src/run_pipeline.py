from pathlib import Path

from .condition_detector import detect_conditions
from .llm_comparator import (
    build_prompt,
    call_llm,
    parse_llm_response,
    validate_llm_response,
)
from .pdf_extractor import process_pdf


# Fallback only, used when the trained model file is missing so the app
# still runs. Real scores come from src/image_model.py.
DEFAULT_CNN_PREDICTIONS = {
    "pneumonia": 0.72,
    "pleural_effusion": 0.18,
    "pneumothorax": 0.05,
    "atelectasis": 0.36,
    "cardiomegaly": 0.09,
}


PLAIN_LANGUAGE = {
    "pneumonia": "an infection that can cause inflammation in the lungs",
    "pleural_effusion": "extra fluid around a lung",
    "pneumothorax": "air around a lung that may cause it to partly collapse",
    "atelectasis": "an area of the lung that is not fully expanded",
    "cardiomegaly": "a heart that appears larger than usual on the image",
}


def build_local_explanation(detected_conditions, predictions):
    """Create a source-aware explanation when Bedrock is unavailable."""

    supported_report_findings = {
        item["condition"]: item
        for item in detected_conditions
        if item["status"] in {"mentioned", "possible"}
    }

    strongest = max(predictions, key=predictions.get)
    strongest_score = predictions[strongest]

    if supported_report_findings:
        report_names = ", ".join(
            condition.replace("_", " ")
            for condition in supported_report_findings
        )

        first = (
            "The written radiology report mentions or suggests "
            f"{report_names}. These statements come from the report, "
            "not from the experimental image model."
        )
    else:
        first = (
            "The written radiology report does not clearly mention any of the "
            "five conditions supported by this prototype."
        )

    agreements = []
    disagreements = []

    for condition, item in supported_report_findings.items():
        score = predictions.get(condition, 0.0)

        if score >= 0.50:
            agreements.append(condition.replace("_", " "))
        else:
            disagreements.append(
                f"{condition.replace('_', ' ')} "
                f"(model score {score:.1%})"
            )

    if agreements:
        second = (
            "The report and image model pointed in the same general direction "
            f"for {', '.join(agreements)}."
        )
    elif disagreements:
        second = (
            "The written report and experimental image model did not agree for "
            f"{', '.join(disagreements)}. The radiologist's written report "
            "should not be overruled by this model."
        )
    else:
        second = (
            "The image model's highest score was "
            f"{strongest_score:.1%} for "
            f"{strongest.replace('_', ' ')}. This is an experimental score, "
            "not the probability that the condition is present."
        )

    third = (
        "This prototype cannot provide a diagnosis. A qualified healthcare "
        "professional can interpret the original X-ray and report together "
        "with the patient's symptoms, medical history, and other test results."
    )

    return f"{first}\n\n{second}\n\n{third}"


def run_pipeline(pdf_path, cnn_predictions=None, use_llm=True):
    """Extract a report, compare it with predictions, and return UI-ready data."""

    pdf_path = Path(pdf_path)
    predictions = cnn_predictions or DEFAULT_CNN_PREDICTIONS
    report = process_pdf(pdf_path)

    if not report["findings"] and not report["impression"]:
        raise ValueError("No readable text was found in the uploaded PDF.")

    detected_conditions = detect_conditions(report)
    report_data = {
        **report,
        "report_conditions": detected_conditions,
        "cnn_predictions": predictions,
    }

    warnings = []

    if use_llm:
        try:
            prompt = build_prompt(report_data)
            raw_response = call_llm(prompt)
            parsed_response, parsing_warnings = parse_llm_response(raw_response)
            validation_warnings = validate_llm_response(parsed_response)

            return {
                **parsed_response,
                "report": report,
                "detected_conditions": detected_conditions,
                "warnings": parsing_warnings + validation_warnings,
                "used_llm": True,
            }
        except Exception as error:
            warnings.append(
                "Amazon Bedrock was unavailable, so the local fallback was used: "
                f"{error}"
            )

    return {
        "report_id": report["report_id"],
        "comparisons": [],
        "patient_explanation": build_local_explanation(
            detected_conditions, predictions
        ),
        "disclaimer": (
            "This information is for educational purposes only and is not a "
            "medical diagnosis."
        ),
        "report": report,
        "detected_conditions": detected_conditions,
        "warnings": warnings,
        "used_llm": False,
    }
