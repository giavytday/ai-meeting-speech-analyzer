import torch
import os
import gradio as gr
from langchain.llms import HuggingFaceHub
from transformers import pipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

# LLM Setup
my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com"
}

params = {
    GenParams.MAX_NEW_TOKENS: 800,
    GenParams.TEMPERATURE: 0.1,
}

# Note: Using Llama-3 model ID even though the variable is named LLAMA2_model
LLAMA2_model = Model(
    model_id='meta-llama/llama-3-2-11b-vision-instruct', 
    credentials=my_credentials,
    params=params,
    project_id="skills-network",
)

llm = WatsonxLLM(LLAMA2_model)

# Prompt Template 
temp = """
<s>[INST] <<SYS>>
List the key points with details from the context:
<</SYS>>
The context : {context} [/INST]
"""

pt = PromptTemplate(
    input_variables=["context"],
    template=temp
)

prompt_to_LLAMA2 = LLMChain(llm=llm, prompt=pt)

# --- Speech to Text Function ---
def transcript_audio(audio_file):
    # Initialize the speech recognition pipeline
    pipe = pipeline(
        "automatic-speech-recognition",
        model="openai/whisper-tiny.en",
        chunk_length_s=30,
    )
    
    # Transcribe the audio file
    transcript_txt = pipe(audio_file, batch_size=8)["text"]
    
    # Run the chain: combine transcript with prompt and send to LLM
    result = prompt_to_LLAMA2.run(transcript_txt)
    
    return result

# Gradio Interface
audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox()

iface = gr.Interface(
    fn=transcript_audio, 
    inputs=audio_input, 
    outputs=output_text, 
    title="Audio Transcription & Analysis App",
    description="Upload an audio file to get a summarized transcription."
)

iface.launch(server_name="0.0.0.0", server_port=7860)