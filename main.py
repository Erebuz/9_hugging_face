import os

import torch
from dotenv import load_dotenv
from transformers import pipeline, TextGenerationPipeline, GenerationConfig

model_name = "Qwen/Qwen2.5-1.5B-Instruct"


def load_qwen_model() -> TextGenerationPipeline:
    print(f"Loading model: {model_name}")

    text_generator = pipeline(
        "text-generation",
        model=model_name,
        dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
        model_kwargs={"load_in_4bit": True} if torch.cuda.is_available() else {},
        token=os.getenv('HF_TOKEN'),
    )

    return text_generator

def generate_text(prompt: str, max_length=512, temperature=0.7) -> str:
    generator = load_qwen_model()

    config = GenerationConfig(
        max_new_tokens=max_length,
        temperature=temperature,
        do_sample=True,
        pad_token_id=generator.tokenizer.eos_token_id
    )

    generator.generation_config = config

    outputs = generator(prompt)
    
    return outputs[0]['generated_text']

if __name__ == "__main__":
    load_dotenv('.env')

    prompt = 'Ну-ка ответь мне на вопрос - почему я водовоз?'
    response = generate_text(prompt, max_length=512)

    print(response)