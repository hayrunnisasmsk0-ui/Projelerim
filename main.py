import threading
import tkinter as tk
from tkinter import filedialog, scrolledtext

import requests

API_URL = "http://localhost:11434/api/chat"
MODEL = "qwen2.5:3b"

messages = []
busy = False
attached_documents = []


def add_document():
    paths = filedialog.askopenfilenames(
        title="Sohbete belge ekle",
        filetypes=[("Metin belgeleri", "*.txt *.md *.csv *.log"), ("Tüm dosyalar", "*.*")],
    )
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as document:
                content = document.read()
            if not content.strip():
                append_message("Sistem", f"{path.rsplit('/', 1)[-1]} boş olduğu için eklenmedi.")
                continue
            attached_documents.append((path.rsplit("/", 1)[-1], content))
        except (OSError, UnicodeError) as error:
            append_message("Sistem", f"Belge okunamadı: {error}")
    update_document_list()


def update_document_list():
    doc_label.configure(text="  ·  ".join(name for name, _ in attached_documents) or "Belge eklenmedi")


def append_message(role, content):
    chat_area.configure(state=tk.NORMAL)
    tag = "user" if role == "Sen" else "assistant"
    chat_area.insert(tk.END, f"{role}\n", f"{tag}_label")
    chat_area.insert(tk.END, f"{content.strip()}\n\n", f"{tag}_text")
    chat_area.configure(state=tk.DISABLED)
    chat_area.see(tk.END)


def set_busy(value):
    global busy
    busy = value
    send_button.configure(state=tk.DISABLED if value else tk.NORMAL)
    entry.configure(state=tk.DISABLED if value else tk.NORMAL)
    status_label.configure(
        text="Yanıt hazırlanıyor…" if value else "●  Yerel model hazır",
        fg="#f4b860" if value else "#53c991",
    )
    if not value:
        entry.focus_set()


def finish_response(answer=None, error=None):
    if answer is not None:
        append_message("Asistan", answer)
        messages.append({"role": "assistant", "content": answer})
    elif error:
        append_message("Sistem", error)
    set_busy(False)


def request_answer(user_text):
    try:
        response = requests.post(
            API_URL,
            json={"model": MODEL, "messages": messages, "stream": False},
            timeout=120,
        )
        response.raise_for_status()
        answer = response.json()["message"]["content"]
        window.after(0, lambda: finish_response(answer=answer))
    except requests.RequestException as error:
        window.after(
            0,
            lambda message=str(error): finish_response(
                error=f"Ollama bağlantısı kurulamadı. Ollama'nın çalıştığını kontrol et.\n\nAyrıntı: {message}"
            ),
        )
    except (KeyError, ValueError) as error:
        window.after(0, lambda message=str(error): finish_response(error=f"Model yanıtı okunamadı: {message}"))


def send_message(event=None):
    user_text = entry.get().strip()
    if not user_text or user_text == "Mesajını yaz…" or busy:
        return "break"

    entry.delete(0, tk.END)
    prompt = user_text
    if attached_documents:
        document_context = "\n\n".join(
            f"--- Belge: {name} ---\n{content}" for name, content in attached_documents
        )
        prompt += f"\n\nEkli belgeleri dikkate al:\n{document_context}"
    append_message("Sen", user_text + (f"\n📎 {len(attached_documents)} belge eklendi" if attached_documents else ""))
    messages.append({"role": "user", "content": prompt})
    attached_documents.clear()
    update_document_list()
    set_busy(True)
    threading.Thread(target=request_answer, args=(user_text,), daemon=True).start()
    return "break"


def clear_chat():
    if busy:
        return
    messages.clear()
    attached_documents.clear()
    update_document_list()
    chat_area.configure(state=tk.NORMAL)
    chat_area.delete("1.0", tk.END)
    chat_area.configure(state=tk.DISABLED)
    append_message("Asistan", "Merhaba! Ben senin yerel AI asistanınım. Sana nasıl yardımcı olabilirim?")


window = tk.Tk()
window.title("Yerel AI Asistanım")
window.geometry("850x700")
window.minsize(600, 480)
window.configure(bg="#111318")

# Üst başlık ve model durumu
header = tk.Frame(window, bg="#191c23", padx=24, pady=16)
header.pack(fill=tk.X)

brand = tk.Frame(header, bg="#191c23")
brand.pack(side=tk.LEFT)
tk.Label(brand, text="✦", font=("Arial", 22, "bold"), bg="#191c23", fg="#8b9cff").pack(side=tk.LEFT, padx=(0, 12))
title_block = tk.Frame(brand, bg="#191c23")
title_block.pack(side=tk.LEFT)
tk.Label(title_block, text="Yerel AI Asistanım", font=("Arial", 16, "bold"), bg="#191c23", fg="#f3f4f6").pack(anchor="w")
tk.Label(title_block, text=f"Ollama  ·  {MODEL}", font=("Arial", 10), bg="#191c23", fg="#9097a5").pack(anchor="w", pady=(3, 0))

status_label = tk.Label(header, text="●  Yerel model hazır", font=("Arial", 10), bg="#191c23", fg="#53c991")
status_label.pack(side=tk.RIGHT, padx=(12, 0))
clear_button = tk.Button(
    header, text="Sohbeti temizle", command=clear_chat,
    font=("Arial", 9), bg="#252a34", fg="#c5cad4",
    activebackground="#343b49", activeforeground="white",
    relief=tk.FLAT, padx=12, pady=7, cursor="hand2",
)
clear_button.pack(side=tk.RIGHT)

# Mesajlar
content = tk.Frame(window, bg="#111318", padx=22, pady=18)
content.pack(fill=tk.BOTH, expand=True)
chat_area = scrolledtext.ScrolledText(
    content, wrap=tk.WORD, state=tk.DISABLED, relief=tk.FLAT,
    font=("Arial", 12), bg="#191c23", fg="#e5e7eb",
    insertbackground="white", padx=22, pady=20,
    spacing1=3, spacing3=5, selectbackground="#414b66",
)
chat_area.pack(fill=tk.BOTH, expand=True)
chat_area.tag_configure("user_label", foreground="#aeb9ff", font=("Arial", 10, "bold"), spacing1=8)
chat_area.tag_configure("user_text", foreground="#f0f1f5", lmargin1=14, lmargin2=14, rmargin=12)
chat_area.tag_configure("assistant_label", foreground="#69d8a4", font=("Arial", 10, "bold"), spacing1=8)
chat_area.tag_configure("assistant_text", foreground="#d5d8e0", lmargin1=14, lmargin2=14, rmargin=12)
chat_area.tag_configure("Sistem_label", foreground="#f4b860", font=("Arial", 10, "bold"), spacing1=8)
chat_area.tag_configure("Sistem_text", foreground="#e4cba2", lmargin1=14, lmargin2=14, rmargin=12)
append_message("Asistan", "Merhaba! Ben senin yerel AI asistanınım. Sana nasıl yardımcı olabilirim?")

# Mesaj yazma alanı
composer = tk.Frame(window, bg="#111318", padx=22, pady=0)
composer.pack(fill=tk.X, pady=(0, 20))
input_shell = tk.Frame(composer, bg="#252a34", padx=12, pady=8)
input_shell.pack(fill=tk.X)
attach_button = tk.Button(
    input_shell, text="📎", command=add_document,
    font=("Arial", 13), bg="#252a34", fg="#c5cad4",
    activebackground="#343b49", activeforeground="white",
    relief=tk.FLAT, padx=8, cursor="hand2",
)
attach_button.pack(side=tk.LEFT)
entry = tk.Entry(
    input_shell, font=("Arial", 12), bg="#252a34", fg="#f3f4f6",
    insertbackground="white", relief=tk.FLAT, bd=0,
)
entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=8, padx=(4, 12))
entry.insert(0, "Mesajını yaz…")
entry.configure(fg="#8e95a3")

def focus_entry(_event):
    if entry.get() == "Mesajını yaz…":
        entry.delete(0, tk.END)
        entry.configure(fg="#f3f4f6")

entry.bind("<FocusIn>", focus_entry)
entry.bind("<Return>", send_message)
send_button = tk.Button(
    input_shell, text="Gönder  ↑", command=send_message,
    font=("Arial", 10, "bold"), bg="#6577e8", fg="white",
    activebackground="#7888f1", activeforeground="white",
    relief=tk.FLAT, padx=16, pady=9, cursor="hand2",
)
send_button.pack(side=tk.RIGHT)
doc_label = tk.Label(composer, text="Belge eklenmedi", font=("Arial", 9), bg="#111318", fg="#9ca3af")
doc_label.pack(anchor="w", pady=(6, 0))
tk.Label(composer, text="Yanıtlar cihazında, yerel model tarafından oluşturulur.", font=("Arial", 9), bg="#111318", fg="#737b89").pack(anchor="center", pady=(9, 0))

entry.focus_set()
window.mainloop()
