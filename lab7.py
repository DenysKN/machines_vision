#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import os
import sys

import cv2
import numpy as np

try:
    import pytesseract
    from pytesseract import Output
    pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
except ImportError:  # pytesseract не встановлено
    pytesseract = None


# --------------------------------------------------------------------------
# Допоміжні функції
# --------------------------------------------------------------------------
def load_image(path):
    """Зчитує зображення. cv2.imread не вміє шляхи з кирилицею, тому
    читаємо байти через numpy та декодуємо."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Файл не знайдено: {path}")
    data = np.fromfile(path, dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Не вдалося прочитати зображення: {path}")
    return img


def save_image(path, img):
    """Зберігає зображення (також коректно для кириличних шляхів)."""
    ext = os.path.splitext(path)[1] or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError("Не вдалося закодувати результат")
    buf.tofile(path)


def show(title, img):
    """Показує вікно з результатом (лише якщо доступний графічний режим)."""
    try:
        cv2.imshow(title, img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    except cv2.error:
        print("[!] Графічний режим недоступний, вікно не показано.")


# --------------------------------------------------------------------------
# Режим 1: розпізнавання тексту
# --------------------------------------------------------------------------
def preprocess_for_ocr(img):
    """Попередня обробка: сірий -> збільшення -> шумозаглушення -> бінаризація.
    Повертає чорно-біле зображення, зручне для Tesseract."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Збільшуємо дрібний текст (Tesseract краще працює при висоті символів >= 20 px)
    h, w = gray.shape
    if max(h, w) < 1200:
        gray = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)

    # Зменшуємо шум, зберігаючи краї
    gray = cv2.fastNlMeansDenoising(gray, None, h=15,
                                    templateWindowSize=7, searchWindowSize=21)

    # Автоматичний поріг Отсу
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Tesseract очікує темний текст на світлому фоні
    if np.mean(bw) < 127:
        bw = cv2.bitwise_not(bw)
    return bw


def recognize_text(img, lang="eng", min_conf=40):
    """Виконує OCR. Повертає (повний_текст, список_слів, зображення_з_рамками).
    Кожне слово: (текст, впевненість, x, y, w, h) у координатах оригіналу."""
    if pytesseract is None:
        raise RuntimeError("Не встановлено pytesseract: pip install pytesseract "
                           "(та сам Tesseract OCR)")

    bw = preprocess_for_ocr(img)
    scale = bw.shape[1] / img.shape[1]  # у скільки разів збільшили зображення

    data = pytesseract.image_to_data(bw, lang=lang, config="--psm 6",
                                     output_type=Output.DICT)

    words = []
    result = img.copy()
    for i, txt in enumerate(data["text"]):
        txt = txt.strip()
        try:
            conf = float(data["conf"][i])
        except ValueError:
            conf = -1
        if not txt or conf < min_conf:
            continue
        x = int(data["left"][i] / scale)
        y = int(data["top"][i] / scale)
        w = int(data["width"][i] / scale)
        h = int(data["height"][i] / scale)
        words.append((txt, conf, x, y, w, h))
        cv2.rectangle(result, (x, y), (x + w, y + h), (0, 160, 0), 2)
        cv2.putText(result, f"{conf:.0f}%", (x, max(y - 4, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)

    full_text = pytesseract.image_to_string(bw, lang=lang, config="--psm 6").strip()
    return full_text, words, result, bw


# --------------------------------------------------------------------------
# Режим 2: детектування облич (метод Віоли-Джонса, каскади Хаара)
# --------------------------------------------------------------------------
def load_cascade(name):
    """Завантажує каскад Хаара зі стандартного пакета OpenCV."""
    path = os.path.join(cv2.data.haarcascades, name)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Файл каскаду {name} не знайдено в {cv2.data.haarcascades}.\n"
            "Встановіть: pip install opencv-python (стандартна збірка містить "
            "XML-файли каскадів).")
    cascade = cv2.CascadeClassifier(path)
    if cascade.empty():
        raise RuntimeError(f"Не вдалося завантажити каскад: {path}")
    return cascade


def detect_faces(img):
    """Знаходить обличчя та очі. Повертає (кількість_облич, зображення_з_рамками)."""
    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)  # вирівнювання гістограми

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1,
                                          minNeighbors=5, minSize=(40, 40))
    result = img.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(result, (x, y), (x + w, y + h), (255, 0, 0), 2)
        roi_gray = gray[y:y + h // 2 + h // 8, x:x + w]  # очі - у верхній половині
        eyes = eye_cascade.detectMultiScale(roi_gray, 1.1, 8, minSize=(15, 15))
        for (ex, ey, ew, eh) in eyes:
            cv2.rectangle(result, (x + ex, y + ey), (x + ex + ew, y + ey + eh),
                          (0, 255, 0), 2)
    return len(faces), result


# --------------------------------------------------------------------------
# Точка входу
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="ЛР №7: розпізнавання інформації "
                                             "бібліотекою OpenCV")
    ap.add_argument("mode", choices=["text", "faces"],
                    help="text - розпізнати текст, faces - знайти обличчя")
    ap.add_argument("image", help="шлях до вхідного зображення")
    ap.add_argument("--lang", default="eng",
                    help="мова OCR (eng, ukr, ukr+eng ...), за замовчуванням eng")
    ap.add_argument("--min-conf", type=int, default=40,
                    help="мінімальна впевненість слова, % (за замовч. 40)")
    ap.add_argument("--out", help="файл для збереження результату "
                                  "(за замовч. <ім'я>_result.png)")
    ap.add_argument("--no-gui", action="store_true",
                    help="не відкривати вікно з результатом")
    args = ap.parse_args()

    try:
        img = load_image(args.image)
        base = os.path.splitext(args.image)[0]
        out = args.out or base + "_result.png"

        if args.mode == "text":
            text, words, result, bw = recognize_text(img, args.lang, args.min_conf)
            print("=== Розпізнаний текст ===")
            print(text if text else "(текст не знайдено)")
            print(f"\n=== Слів із впевненістю >= {args.min_conf}%: {len(words)} ===")
            for t, c, x, y, w, h in words:
                print(f"{t:<20} впевненість {c:5.1f}%  рамка x={x} y={y} w={w} h={h}")
            if words:
                avg = sum(w[1] for w in words) / len(words)
                print(f"Середня впевненість: {avg:.1f}%")
            save_image(base + "_binary.png", bw)
        else:
            n, result = detect_faces(img)
            print(f"Знайдено облич: {n}")

        save_image(out, result)
        print(f"Результат збережено: {out}")
        if not args.no_gui:
            show("Result", result)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Помилка: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
