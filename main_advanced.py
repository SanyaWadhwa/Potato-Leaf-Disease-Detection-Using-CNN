from kivy.uix.image import Image as KivyImage
from kivy.app import App
from kivy.core.window import Window

# Set mobile-like window size
Window.size = (360, 640)   # width, height (like phone)
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.filechooser import FileChooserIconView
from kivy.uix.button import Button
from kivy.uix.label import Label
from kivy.uix.scrollview import ScrollView
from kivy.graphics import Color, Rectangle

import numpy as np
from PIL import Image
import tensorflow as tf
import sqlite3
import os

# ------------------ MODEL ------------------
interpreter = tf.lite.Interpreter(model_path="potato_model.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

classes = ["Potato___Early_blight", "Potato___Late_blight", "Potato___healthy"]

# ------------------ INFO ------------------
treatment = {
    "Potato___Early_blight": "Use Mancozeb (2-2.5 g/L water) and remove infected leaves.",
    "Potato___Late_blight": "Apply Chlorothalonil (2 g/L water) and reduce moisture.",
    "Potato___healthy": "Plant is healthy. Maintain proper care."
}

description = {
    "Potato___Early_blight": "Dark spots on leaves caused by fungus.",
    "Potato___Late_blight": "Spreads fast in humid conditions.",
    "Potato___healthy": "No disease detected."
}

# ------------------ DATABASE ------------------
conn = sqlite3.connect("history.db")
c = conn.cursor()

c.execute("""
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    disease TEXT,
    confidence REAL,
    severity TEXT
)
""")
conn.commit()

# ------------------ FUNCTIONS ------------------
def predict(img_path):
    img = Image.open(img_path).convert('RGB').resize((224,224))
    img = np.array(img, dtype=np.float32)/255.0
    img = np.expand_dims(img, 0)

    interpreter.set_tensor(input_details[0]['index'], img)
    interpreter.invoke()
    pred = interpreter.get_tensor(output_details[0]['index'])

    disease = classes[np.argmax(pred)]
    confidence = float(np.max(pred)*100)

    if confidence < 80:
        severity = "Mild"
    elif confidence < 90:
        severity = "Moderate"
    else:
        severity = "Severe"

    return disease, confidence, severity


def save_history(disease, confidence, severity):
    c.execute(
        "INSERT INTO history (disease, confidence, severity) VALUES (?, ?, ?)",
        (disease, confidence, severity)
    )
    conn.commit()


def get_history():
    c.execute("SELECT disease, confidence, severity FROM history ORDER BY id DESC")
    return c.fetchall()


# ------------------ UI ------------------
class MainApp(BoxLayout):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.orientation = 'vertical'
        self.padding = 18
        self.spacing = 12

        # 🌱 Background
        with self.canvas.before:
            Color(0.8, 0.95, 0.8, 1)
            self.rect = Rectangle(size=self.size, pos=self.pos)
        self.bind(size=self._update_rect, pos=self._update_rect)

        # 🧾 Logo
        self.logo = KivyImage(
            source="logo.png",
            size_hint=(1, 0.45),
            allow_stretch=True,
            keep_ratio=False
        )
        self.add_widget(self.logo)

        # 🖼️ Image display
        self.image_display = KivyImage(size_hint=(1, 0.35))
        self.add_widget(self.image_display)

        # 📂 File chooser box (white background)
        file_box = BoxLayout(size_hint=(1, 0.3))

        with file_box.canvas.before:
            Color(1, 1, 1, 1)
            self.bg_rect = Rectangle(size=file_box.size, pos=file_box.pos)

        file_box.bind(size=self._update_bg, pos=self._update_bg)

        self.filechooser = FileChooserIconView(path=os.getcwd())
        file_box.add_widget(self.filechooser)
        self.add_widget(file_box)

        # 🔍 Predict button
        self.predict_btn = Button(
            text="🔍 Predict Disease",
            size_hint=(1, 0.15),
            font_size=22,
            background_color=(0, 0.6, 0, 1)
        )
        self.predict_btn.bind(on_press=self.run_prediction)
        self.add_widget(self.predict_btn)

        # 📊 Result
        self.result_label = Label(
            text="Result will appear here",
            size_hint_y=None,
            halign="left",
            valign="top",
            font_size=20,
            color=(0,0,0,1)
        )
        self.result_label.bind(texture_size=self.result_label.setter('size'))

        scroll = ScrollView(size_hint=(1, 0.3))
        scroll.add_widget(self.result_label)
        self.add_widget(scroll)

        # 📜 History button
        self.history_btn = Button(
            text="📜 Show History",
            size_hint=(1, 0.1),
            font_size=18,
            background_color=(0.2, 0.5, 0.8, 1)
        )
        self.history_btn.bind(on_press=self.show_history)
        self.add_widget(self.history_btn)

        # 📜 History display
        self.history_label = Label(
            size_hint_y=None,
            color=(0,0,0,1),
            halign="left",
            valign="top"
        )
        self.history_label.bind(texture_size=self.history_label.setter('size'))

        scroll_history = ScrollView(size_hint=(1, 0.3))
        scroll_history.add_widget(self.history_label)
        self.add_widget(scroll_history)

    def _update_rect(self, *args):
        self.rect.pos = self.pos
        self.rect.size = self.size

    def _update_bg(self, instance, value):
        self.bg_rect.pos = instance.pos
        self.bg_rect.size = instance.size

    def run_prediction(self, instance):
        if self.filechooser.selection:
            path = self.filechooser.selection[0]

            self.image_display.source = path
            self.image_display.reload()

            disease, confidence, severity = predict(path)
            save_history(disease, confidence, severity)

            result_text = f"""
🌿 Disease: {disease}

📊 Confidence: {confidence:.2f}%
⚠ Severity: {severity}

📝 Description:
{description[disease]}

💊 Treatment:
{treatment[disease]}
"""
            self.result_label.text = result_text
        else:
            self.result_label.text = "⚠ Please select an image first"

    def show_history(self, instance):
        records = get_history()

        if not records:
            self.history_label.text = "No history yet"
            return

        text = "📜 Prediction History:\n\n"
        for r in records:
            text += f"🌿 {r[0]}\n📊 {r[1]:.1f}% | ⚠ {r[2]}\n\n"

        self.history_label.text = text


class PotatoApp(App):
    def build(self):
        return MainApp()


if __name__ == "__main__":
    PotatoApp().run()