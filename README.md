## Prototype Development for Image Captioning Using the BLIP Model and Gradio Framework

### AIM:
To design and deploy a prototype application for image captioning by utilizing the BLIP image-captioning model and integrating it with the Gradio UI framework for user interaction and evaluation.

### PROBLEM STATEMENT:

Manually writing descriptive captions for large collections of images is time-consuming and inconsistent, and raw vision-language models lack an accessible interface for non-technical users. There is a need for an interactive web-based prototype that accepts user-uploaded images and automatically generates accurate, natural-language captions in real time.

### DESIGN STEPS:

#### STEP 1:Environment Setup & API Configuration

Import the required Python libraries (os, io, base64, requests, json, PIL, gradio) and load the API credentials and model endpoint URL from the environment variables (.env file).

#### STEP 2:Image Preprocessing & Model Inference Function

Create a helper function to convert uploaded PIL images into Base64-encoded strings and send them via HTTP POST requests to the BLIP (Salesforce/blip-image-captioning-base) image-to-text model endpoint to retrieve the generated caption.

#### STEP 3: Gradio UI Integration & Deployment

Build an interactive web interface using gr.Interface with an image upload component, sample example images, and a text output box, then launch the local Gradio server for user interaction and evaluation.

### PROGRAM:
```
import os
import io
import json
import base64
import requests
import gradio as gr

from PIL import Image
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

hf_api_key = os.environ.get("HF_API_KEY")
ENDPOINT_URL = os.environ.get("HF_API_ITT_BASE")

if not hf_api_key:
    raise ValueError("HF_API_KEY is missing")

if not ENDPOINT_URL:
    raise ValueError("HF_API_ITT_BASE is missing")

print("API Key loaded successfully")
print("Endpoint:", ENDPOINT_URL)

def get_completion(inputs, parameters=None):

    headers = {
        "Authorization": f"Bearer {hf_api_key}",
        "Content-Type": "application/json"
    }

    data = {
        "inputs": inputs
    }

    if parameters is not None:
        data.update({"parameters": parameters})

    response = requests.post(
        ENDPOINT_URL,
        headers=headers,
        data=json.dumps(data),
        timeout=120
    )

    print("Status Code:", response.status_code)
    print("Server Response:", response.text)

    if response.status_code != 200:
        return {
            "error": response.text,
            "status_code": response.status_code
        }

    return response.json()

def image_to_base64_str(pil_image):

    byte_arr = io.BytesIO()

    pil_image = pil_image.convert("RGB")

    pil_image.save(byte_arr, format="PNG")

    byte_arr = byte_arr.getvalue()

    return base64.b64encode(
        byte_arr
    ).decode("utf-8")

def captioner(image):

    if image is None:
        return "Please upload an image."

    base64_image = image_to_base64_str(image)

    result = get_completion(base64_image)

    print("Final Result:", result)

    if isinstance(result, dict):

        if "error" in result:
            return (
                "API Error ("
                + str(result.get("status_code", "Unknown"))
                + "): "
                + str(result["error"])
            )

        if "generated_text" in result:
            return result["generated_text"]

    if isinstance(result, list):

        if len(result) > 0 and "generated_text" in result[0]:
            return result[0]["generated_text"]

    return "Unexpected API response: " + str(result)

gr.close_all()

demo = gr.Interface(
    fn=captioner,

    inputs=gr.Image(
        label="Upload your favourite image",
        type="pil"
    ),

    outputs=gr.Textbox(
        label="Generated Image Caption"
    ),

    title="AI Image Caption Generator using BLIP",

    description="Upload any image to generate an automatic caption using AI.",

    allow_flagging="never"
)

demo.launch(
    share=False,
    server_port=7860
)
```
### OUTPUT:
<img width="992" height="537" alt="image" src="https://github.com/user-attachments/assets/072e1241-26e7-4d0c-ab76-038af518fb45" />

### RESULT:
Thus, a prototype application for automatic image captioning using the BLIP vision-language model and the Gradio UI framework was successfully designed, deployed, and evaluated with real-time image inputs.
