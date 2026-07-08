"""Gradio user interfaces for TorchRiver."""

from __future__ import annotations

import json
import re
from typing import Dict, Optional


def default_labels(lang: str = "en") -> Dict[str, str]:
    if str(lang).lower().startswith("ar"):
        return {
            "station": "اختر المحطة / النهر",
            "horizon": "مدى التوقع",
            "predict_button": "توقّع الآن",
            "output": "نتيجة التوقع",
            "warning": "تحذير انخفاض التدفق",
            "normal": "تدفق طبيعي",
        }
    return {
        "station": "Monitoring station / river",
        "horizon": "Forecast horizon",
        "predict_button": "Predict now",
        "output": "Prediction result",
        "warning": "Low-flow warning",
        "normal": "Normal flow",
    }


def build_gradio_app(project, title: Optional[str] = None, lang: Optional[str] = None, direction: Optional[str] = None, labels: Optional[Dict[str, str]] = None, logo: Optional[str] = None, output_mode: str = "text"):
    """Build a Gradio Blocks app without launching it."""
    try:
        import gradio as gr
    except ImportError as exc:
        raise ImportError("Install gradio to launch the UI: pip install gradio") from exc

    lang = lang or project.lang
    direction = direction or project.direction
    merged_labels = default_labels(lang)
    if labels:
        merged_labels.update(labels)
    title = title or project.title or "River Low-Flow Early Warning System"

    stations = project.station_options()
    if not stations:
        stations = ["No stations available"]
    horizons = [f"+{h} days" for h in project.horizons]

    def predict_endpoint(station, horizon):
        horizon_digits = re.findall(r"\d+", str(horizon))
        h = int(horizon_digits[0]) if horizon_digits else int(project.horizons[0])
        result = project.predict(station=station, horizon=h)
        if output_mode == "json":
            return result
        status_label = merged_labels["warning"] if result.get("probability", 0) >= 0.5 else merged_labels["normal"]
        return (
            f"Station: {result['station_name']} ({result['station_code']})\n"
            f"Horizon: +{result['horizon']} days\n"
            f"Last date: {result['last_date']}\n"
            f"Low-flow probability: {result['probability']:.2%} ({result['probability']:.4f})\n"
            f"Status: {result['status']} - {status_label}"
        )

    css = "body, .gradio-container { direction: %s; }" % ("rtl" if direction == "rtl" else "ltr")
    with gr.Blocks(title=title, css=css) as demo:
        if logo:
            gr.Image(value=logo, label="Logo", show_label=False, interactive=False, height=90)
        gr.Markdown(f"# {title}")
        with gr.Row():
            with gr.Column(scale=1):
                station_input = gr.Dropdown(choices=stations, value=stations[0], label=merged_labels["station"])
                horizon_input = gr.Dropdown(choices=horizons, value=horizons[0], label=merged_labels["horizon"])
                button = gr.Button(merged_labels["predict_button"], variant="primary")
            with gr.Column(scale=2):
                if output_mode == "json":
                    output = gr.JSON(label=merged_labels["output"])
                else:
                    output = gr.Textbox(label=merged_labels["output"], lines=8, interactive=False)
        button.click(predict_endpoint, inputs=[station_input, horizon_input], outputs=output, api_name="predict")
    return demo
