# main.py
import threading
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch

# ---- Try to import heavy libs and show friendly error if missing ----
try:
    from transformers import BlipProcessor, BlipForConditionalGeneration
except Exception as e:
    msg = (
       "One or more required packages are not installed.\n\nInstall them using:\n  pip install -r requirements.txt\n\nIf you see a torch error, install the correct version from the PyTorch website.\n\nError details:\n"
    )
    raise RuntimeError(msg)

# --------- Config ----------
MODEL_NAME = "Salesforce/blip-image-captioning-base"
DISPLAY_MAX_SIZE = (1600, 1200)  # Maximum image preview size (still keeps aspect ratio)
# --------------------------

class CaptionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("AI Image Captioning — Offline (BLIP)")
        self.root.configure(bg="#f7f7f7")

        # Fullscreen / resizable
        self.root.state('zoomed')  # Maximized window
        self.root.resizable(True, True)

        # Frames
        top = tk.Frame(root, bg="#f7f7f7", pady=10)
        top.pack(fill="x")

        mid = tk.Frame(root, bg="#f7f7f7", pady=10)
        mid.pack(expand=True, fill="both")

        bottom = tk.Frame(root, bg="#f7f7f7", pady=10)
        bottom.pack(fill="x")

        # Title
        tk.Label(
            top,
            text="AI Image Captioning (BLIP) — Offline",
            font=("Segoe UI", 20, "bold"),
            bg="#f7f7f7",
            fg="#333"
        ).pack()

        # Preview frame
        preview_frame = tk.Frame(mid, bg="#ffffff", padx=10, pady=10, relief="ridge", bd=2)
        preview_frame.pack(expand=True, fill="both")

        self.preview_label = tk.Label(preview_frame, bg="#eaeaea", relief="flat")
        self.preview_label.pack(expand=True, fill="both")

        # Buttons
        btn_frame = tk.Frame(bottom, bg="#f7f7f7")
        btn_frame.pack(pady=8)

        button_style = {
            "width": 16,
            "height": 2,
            "font": ("Segoe UI", 11, "bold"),
            "fg": "white",
            "bg": "#4a90e2",
            "activebackground": "#3b78c2",
            "activeforeground": "white",
            "bd": 0,
            "relief": "flat",
        }

        self.open_btn = tk.Button(btn_frame, text="Open Image", command=self.open_image, **button_style)
        self.open_btn.grid(row=0, column=0, padx=10)

        self.gen_btn = tk.Button(btn_frame, text="Generate Caption", state="disabled", command=self.generate_caption, **button_style)
        self.gen_btn.grid(row=0, column=1, padx=10)

        self.save_btn = tk.Button(btn_frame, text="Save Caption", state="disabled", command=self.save_caption, **button_style)
        self.save_btn.grid(row=0, column=2, padx=10)

        # Status
        self.status_var = tk.StringVar(value="Model: loading...")
        tk.Label(root, textvariable=self.status_var, fg="#4a90e2", bg="#f7f7f7", font=("Segoe UI", 12)).pack()

        # Caption box
        self.caption_box = tk.Text(
            root,
            height=5,
            wrap="word",
            font=("Segoe UI", 13),
            relief="ridge",
            bd=2
        )
        self.caption_box.pack(padx=20, pady=20, expand=True, fill="both")

        # Internal
        self.image_path = None
        self.pil_image = None
        self.tk_image = None
        self.caption_text = ""

        # Load model in background
        self.processor = None
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        threading.Thread(target=self.load_model, daemon=True).start()

    def load_model(self):
        try:
            self.update_status(f"Loading model ({MODEL_NAME}) on {self.device} ... (first run downloads files)")
            self.processor = BlipProcessor.from_pretrained(MODEL_NAME)
            self.model = BlipForConditionalGeneration.from_pretrained(MODEL_NAME)
            self.model.to(self.device)
            self.update_status("Model loaded. Ready ✅")
        except Exception as e:
            self.update_status("Error loading model. See message.")
            messagebox.showerror("Model load error", f"Loading model was unsucessful \n{e}")

    def update_status(self, text):
        self.status_var.set(text)

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp;*.gif")])
        if not path:
            return
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            messagebox.showerror("Open image error", f"Can't open the image\n{e}")
            return

        self.image_path = path
        self.pil_image = img
        self.show_preview(img)
        self.gen_btn.config(state="normal")
        self.caption_box.config(state="normal")
        self.caption_box.delete("1.0", tk.END)
        self.caption_box.insert("1.0", "Ready to generate caption.")
        self.caption_box.config(state="disabled")
        self.save_btn.config(state="disabled")
        self.caption_text = ""

    def show_preview(self, pil_img):
        frame_width = self.preview_label.winfo_width()
        frame_height = self.preview_label.winfo_height()
        img = pil_img.copy()
        img.thumbnail((frame_width or DISPLAY_MAX_SIZE[0], frame_height or DISPLAY_MAX_SIZE[1]))
        self.tk_image = ImageTk.PhotoImage(img)
        self.preview_label.config(image=self.tk_image)

    def generate_caption(self):
        if self.pil_image is None:
            messagebox.showwarning("No image", "Use an image")
            return
        if self.model is None or self.processor is None:
            messagebox.showwarning("Model not ready", "Loading... please wait")
            return
        threading.Thread(target=self._generate_caption_bg, daemon=True).start()

    def _generate_caption_bg(self):
        try:
            self.update_status("Generating caption..." ) 
            # prepare image for model 
            inputs = self.processor(images=self.pil_image,return_tensors="pt").to(self.device) 
            with torch.no_grad():
                out = self.model.generate(**inputs, max_length=60) 
                caption = self.processor.decode(out[0], skip_special_tokens=True) 
                self.caption_text = caption.strip() 
                self.caption_box.config(state="normal") 
                self.caption_box.delete("1.0", tk.END) 
                self.caption_box.insert("1.0", self.caption_text) 
                self.caption_box.config(state="disabled") 
                self.save_btn.config(state="normal") 
                self.update_status("Caption generated ") 
        except Exception as e: 
            self.update_status("Error during generation.") 
            messagebox.showerror("Generation error", f"Error accured while generating caption:\n{e}")
        
    def save_caption(self):
        if not self.caption_text:
            messagebox.showwarning("No caption", "No caption found")
            return
        save_path = filedialog.asksaveasfilename(defaultextension=".txt", filetypes=[("Text files","*.txt")])
        if not save_path:
            return
        try:
            with open(save_path, "w", encoding="utf-8") as f:
                f.write(self.caption_text)
            messagebox.showinfo("Saved", f"Caption saved to:\n{save_path}")
        except Exception as e:
            messagebox.showerror("Save error", f"Saving error:\n{e}")


if __name__ == "__main__":
    root = tk.Tk()
    app = CaptionApp(root)
    root.mainloop()
