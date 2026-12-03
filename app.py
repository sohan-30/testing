import os

from dotenv import load_dotenv
from flask import Flask, render_template, request
from openai import APIError, APITimeoutError, OpenAI

load_dotenv()

app = Flask(__name__)
api_key = os.getenv("GEMINI_API_KEY")
model = os.getenv("GEMINI_MODEL")
client = OpenAI(
    api_key=api_key,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
) if api_key else None


@app.route("/", methods=["GET", "POST"])
def index():
    prompt = ""
    response = ""
    error = ""

    if request.method == "POST":
        prompt = request.form.get("prompt", "").strip()
        if not prompt:
            error = "Please enter a message."
        elif not client or not model:
            missing = []
            if not api_key:
                missing.append("GEMINI_API_KEY")
            if not model:
                missing.append("GEMINI_MODEL")
            app.logger.warning("Gemini configuration missing: %s", ", ".join(missing))
            error = "Gemini is not configured."
        else:
            try:
                result = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    timeout=30.0,
                )
                response = result.choices[0].message.content or ""
            except (APITimeoutError, APIError) as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code is None:
                    app.logger.warning("Gemini request failed: %s", type(exc).__name__)
                else:
                    app.logger.warning(
                        "Gemini request failed: %s (HTTP status %s)",
                        type(exc).__name__,
                        status_code,
                    )
                error = "Gemini is temporarily unavailable."
            except Exception:
                error = "Could not get a response."

    return render_template("index.html", prompt=prompt, response=response, error=error)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
