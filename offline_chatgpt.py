from llama_cpp import Llama
import gradio as gr
import os
from datetime import datetime

# YOUR APP SETTINGS 
APP_NAME = "ChennaiAI" # Change this to your app name
MODEL_PATH = r"C:\Users\Elakeya\OneDrive\Desktop\Phi-3-mini-4k-instruct-q4.gguf"
LOGO = "🤖" # Change emoji

# LOAD MODEL 
print(f"Loading {APP_NAME}...")
llm = Llama(
    model_path=MODEL_PATH,
    n_ctx=4096,
    n_threads=8,
    n_gpu_layers=0, # Set 35 for Nvidia GPU
    verbose=False
)

def ai_reply(message, history):
    history = history or []

    # System prompt = This makes your app behave differently
    system_prompt = f"<|system|>You are {APP_NAME}, a helpful AI assistant made in India.<|end|>\n"

    prompt = system_prompt
    for user_msg, bot_msg in history:
        prompt += f"<|user|>{user_msg}<|end|>\n<|assistant|>{bot_msg}<|end|>\n"
    prompt += f"<|user|>{message}<|end|>\n<|assistant|>"

    output = llm(prompt, max_tokens=512, temperature=0.7, stop=["<|user|>", "<|end|>"])
    response = output['choices'][0]['text'].strip()

    history.append((message, response))
    return "", history

def save_chat(history):
    if not history: 
        return "No chat to save"
    filename = f"chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    with open(filename, "w", encoding="utf-8") as f:
        for user, bot in history:
            f.write(f"You: {user}\nAI: {bot}\n\n")
    return f"Saved as {filename}"

# YOUR APP UI 
with gr.Blocks(title=APP_NAME, theme=gr.themes.Soft()) as app:
    gr.Markdown(f"# {LOGO} {APP_NAME}")
    gr.Markdown("Your own offline AI assistant. Built with Python.")

    # Explicitly set type="tuples" so Gradio knows you are passing [(user, bot)] lists
    chatbot = gr.Chatbot(height=500, label="Chat", type="tuples")
    
    with gr.Row():
        msg = gr.Textbox(label="Ask me anything", placeholder="Type here...", scale=4)
        send = gr.Button("Send", scale=1)

    with gr.Row():
        clear = gr.Button("Clear Chat")
        save = gr.Button("Save Chat")

    status = gr.Textbox(label="Status", interactive=False)

    # Simplified event triggers to handle message submission and clearing the input box cleanly
    send.click(ai_reply, [msg, chatbot], [msg, chatbot])
    msg.submit(ai_reply, [msg, chatbot], [msg, chatbot])
    clear.click(lambda: None, None, chatbot)
    save.click(save_chat, chatbot, status)

app.launch(share=True)
