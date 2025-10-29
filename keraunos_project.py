# pip install openai-whisper gradio ddgs requests edge-tts
#pip install --upgrade gradio


import requests
import gradio as gr
import whisper
from ddgs import DDGS
# from gradio.components import CheckboxGroup
import edge_tts
import asyncio
import tempfile


# Load Whisper (local, no tokens needed)
device = "cpu"
model = whisper.load_model("small", device=device)  # or "small", "medium", "large" for more accuracy

N8N_WEBHOOK_URL = "https://your-n8n-instance/webhook/test"  # Replace with your actual webhook

def transcribe(audio_path):
    print("AUDIO PATH:", audio_path)
    if audio_path is None:
        print("No audio received")
        return ""
    try:
        result = model.transcribe(audio_path)
        print("RESULT:", result)
        return result["text"]
    except Exception as e:
        print("Error in transcription:", str(e))
        return f"ERROR: {str(e)}"

def duck_images(prompt, n=2):
    if not prompt or not prompt.strip():
        return []
    try:
        with DDGS() as ddgs:
            results = ddgs.images(prompt, max_results=n)
            images = []
            for item in results:
                img_url = item.get("image")
                if img_url and any(ext in img_url.lower() for ext in ["jpg", "jpeg", "png"]):
                    images.append(img_url)
            return list(dict.fromkeys(images))
    except Exception as e:
        print("DuckDuckGo image search error:", str(e))
        return []

async def generate_tts_async(text, voice="en-US-AriaNeural"):
    try:
        # Use male voices: en-US-ChristopherNeural, en-US-EricNeural, en-US-GuyNeural
        communicate = edge_tts.Communicate(text, voice="en-US-ChristopherNeural") #
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix='.mp3')
        await communicate.save(temp_file.name)
        return temp_file.name
    except Exception as e:
        print(f"TTS Error: {e}")
        return None

def generate_tts(text):
    return asyncio.run(generate_tts_async(text))

def workflow(audio_path, state):
    transcript = transcribe(audio_path)
    images = duck_images(transcript)
    # Generate TTS response
    if images:
        tts_text = f"Here are your search results - {len(images)} images returned for your search of {transcript.strip()}"
    else:
        tts_text = f"Sorry, no images found for your search of {transcript.strip()}"
    
    tts_audio = generate_tts(tts_text)
    state['audio'] = audio_path
    state['transcript'] = transcript
    state['images'] = images
    state['selected'] = []
    return transcript, images, gr.update(choices=images, value=[]), tts_audio, state

def send_selected(selected_urls):
    # POST all selected URLs in one go to n8n
    try:
        payload = {"image_urls": selected_urls}
        response = requests.post(N8N_WEBHOOK_URL, json=payload, timeout=5)
        response.raise_for_status()
        return f"Success: Sent {len(selected_urls)} URLs to n8n ({response.status_code})"
    except Exception as e:
        return f"Error: {str(e)}"

def search_again(state):
    transcript = state.get('transcript', '')
    images = duck_images(transcript)
    state['images'] = images
    state['selected'] = []
    return images, gr.update(choices=images, value=[]), state

def clear_all(state):
    state = {}
    return "", [], gr.update(choices=[], value=[]), state

with gr.Blocks() as demo:
    state = gr.State({})
    gr.Markdown("## Audio-to-HD Images Workflow")
    audio = gr.Audio(label="Record your prompt", type="filepath")

    btn_run = gr.Button("Transcribe and Search Images")
    transcription = gr.Textbox(label="Transcription")
    tts_audio = gr.Audio(label="Voice Response", autoplay=True)
    gallery = gr.Gallery(label="HD Image Results", columns=4)
    checkboxes = gr.CheckboxGroup(label="Select images to send to n8n", choices=[], interactive=True)
    send_btn = gr.Button("Send Selected Images to n8n/Google Sheet")
    btn_search = gr.Button("Search Again (same transcript)")
    webhook_status = gr.Textbox(label="n8n Webhook Status", interactive=False)
    btn_clear = gr.Button("Clear & Start New Recording")

    btn_run.click(
        workflow,
        inputs=[audio, state],
        outputs=[transcription, gallery, checkboxes, tts_audio, state],
    )
    send_btn.click(
        send_selected,
        inputs=[checkboxes],
        outputs=[webhook_status],
    )
    btn_search.click(
        search_again,
        inputs=[state],
        outputs=[gallery, checkboxes, state],
    )
    btn_clear.click(
        clear_all,
        inputs=[state],
        outputs=[audio, gallery, checkboxes, transcription, webhook_status, state],
    )

demo.launch()