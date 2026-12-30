"""
main.py — автоматизация мини-игры «Токарный станок» в Amazing Online.
Запуск из cmd (от администратора): python main.py
Пути templates и debug привязаны к папке, где лежит этот файл.
"""

import glob
import os
import threading
import time
from pathlib import Path
from typing import Optional

import cv2
import keyboard
import numpy as np
import pyautogui

pyautogui.FAILSAFE = True
pyautogui.PAUSE = 0.01

# --- КАЛИБРОВКА ---
REFERENCE_GRID = (529, 196, 874, 508)
TARGET_GRID = (1054, 215, 1396, 499)
INVENTORY = (538, 615, 1430, 809)
START_BUTTON = (984, 880)

MATCH_THRESHOLD = 0.70
INVENTORY_THRESHOLD = 0.62
VERIFY_THRESHOLD = 0.62
USE_MASK_FALLBACK = False
MAX_CELL_RETRIES = 3
DEDUP_RADIUS_PX = 24
CLICK_START_ANYWAY = False

# --- НАСТРОЙКИ СКОРОСТИ ---
MOVE_DURATION = 0.14
ACTION_DELAY = 0.06

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
DEBUG_DIR = BASE_DIR / "debug"


def load_templates() -> dict:
    TEMPLATES_DIR.mkdir(parents=True, exist_ok=True)
    templates = {}
    for path in sorted(glob.glob(str(TEMPLATES_DIR / "*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is not None:
            templates[name] = img
    return templates


def screenshot_region(region) -> np.ndarray:
    x1, y1, x2, y2 = [int(v) for v in region]
    w, h = max(1, x2 - x1), max(1, y2 - y1)
    shot = pyautogui.screenshot(region=(x1, y1, w, h))
    return cv2.cvtColor(np.array(shot), cv2.COLOR_RGB2BGR)


def cell_bounds(region, rows: int, cols: int, r: int, c: int, pad: int = 0) -> tuple:
    x1, y1, x2, y2 = region
    cw = (x2 - x1) / cols
    ch = (y2 - y1) / rows
    return (
        int(x1 + c * cw - pad),
        int(y1 + r * ch - pad),
        int(x1 + (c + 1) * cw + pad),
        int(y1 + (r + 1) * ch + pad),
    )


def match_template_best(screen: np.ndarray, templates: dict, threshold: float) -> Optional[dict]:
    best = None
    screen_gray = cv2.cvtColor(screen, cv2.COLOR_BGR2GRAY)

    for name, tpl in templates.items():
        th, tw = tpl.shape[:2]
        if screen.shape[0] < th or screen.shape[1] < tw:
            continue

        tpl_gray = cv2.cvtColor(tpl, cv2.COLOR_BGR2GRAY)
        res = cv2.matchTemplate(screen_gray, tpl_gray, cv2.TM_CCOEFF_NORMED)
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, mx, _, loc = cv2.minMaxLoc(res)

        score = float(mx)
        cx, cy = int(loc[0] + tw // 2), int(loc[1] + th // 2)

        if score < threshold and USE_MASK_FALLBACK:
            _, mask = cv2.threshold(tpl_gray, 15, 255, cv2.THRESH_BINARY)
            if cv2.countNonZero(mask) > 0:
                mres = cv2.matchTemplate(screen, tpl, cv2.TM_CCORR_NORMED, mask=mask)
                mres = np.nan_to_num(mres, nan=-1.0, posinf=-1.0, neginf=-1.0)
                _, mmx, _, mloc = cv2.minMaxLoc(mres)
                if float(mmx) > score:
                    score = float(mmx)
                    cx, cy = int(mloc[0] + tw // 2), int(mloc[1] + th // 2)

        if score >= threshold and (best is None or score > best["score"]):
            best = {"name": name, "score": score, "center_local": (cx, cy)}

    return best


def identify_item_in_region(region, templates: dict, threshold: float) -> Optional[dict]:
    if not templates:
        return None
    screen = screenshot_region(region)
    hit = match_template_best(screen, templates, threshold)
    if not hit:
        return None
    lx, ly = hit["center_local"]
    return {
        "name": hit["name"],
        "score": hit["score"],
        "center": (int(region[0]) + lx, int(region[1]) + ly),
    }


def read_grid(region, templates: dict, threshold: float) -> list:
    matrix = [[None] * 3 for _ in range(3)]
    print("[*] Матрица сетки:")
    for r in range(3):
        row_names = []
        for c in range(3):
            cell = cell_bounds(region, 3, 3, r, c, pad=3)
            info = identify_item_in_region(cell, templates, threshold)
            if info:
                matrix[r][c] = info["name"]
                row_names.append(f"{info['name']}({info['score']:.2f})")
            else:
                row_names.append("--")
        print(f"    [{r}] " + " ".join(row_names))
    return matrix


def analyze_inventory(region, templates: dict, threshold: float) -> list:
    raw_items = []
    for r in range(2):
        for c in range(8):
            cell = cell_bounds(region, 2, 8, r, c, pad=4)
            info = identify_item_in_region(cell, templates, threshold)
            if info:
                raw_items.append({
                    "name": info["name"],
                    "center": info["center"],
                    "score": info["score"],
                    "used": False,
                })

    raw_items.sort(key=lambda x: x["score"], reverse=True)
    items = []
    for item in raw_items:
        ix, iy = item["center"]
        if any((ix - ex) ** 2 + (iy - ey) ** 2 < DEDUP_RADIUS_PX ** 2 for ex, ey in (k["center"] for k in items)):
            continue
        items.append(item)

    print(f"[*] Предметов в инвентаре (после дедупликации): {len(items)}")
    return items


def drag_and_drop(src: tuple, dst: tuple):
    try:
        pyautogui.moveTo(src[0], src[1], duration=MOVE_DURATION)
        time.sleep(ACTION_DELAY)
        pyautogui.mouseDown(button="left")
        time.sleep(ACTION_DELAY)
        pyautogui.moveTo(dst[0], dst[1], duration=MOVE_DURATION * 1.4)
        time.sleep(ACTION_DELAY)
    finally:
        pyautogui.mouseUp(button="left")
        time.sleep(ACTION_DELAY)


def save_mismatch_debug(r: int, c: int, expected: str, actual: Optional[str], cell_region: tuple):
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    ts = int(time.time() * 1000)
    img = screenshot_region(cell_region)
    fname = f"err_r{r}c{c}_exp-{expected}_got-{actual or 'NONE'}_{ts}.png"
    cv2.imwrite(str(DEBUG_DIR / fname), img)


def pick_source_item(inventory: list, expected: str):
    item = next((it for it in inventory if not it["used"] and it["name"] == expected), None)
    if item:
        return item
    return next((it for it in inventory if it["name"] == expected), None)


def fill_missing_cells(target_matrix: list, templates: dict):
    inventory = analyze_inventory(INVENTORY, templates, INVENTORY_THRESHOLD)
    if not inventory:
        return

    for r in range(3):
        for c in range(3):
            expected = target_matrix[r][c]
            if not expected:
                continue

            check_cell = cell_bounds(TARGET_GRID, 3, 3, r, c, pad=3)
            actual = identify_item_in_region(check_cell, templates, VERIFY_THRESHOLD)
            if actual and actual["name"] == expected:
                continue

            src_item = pick_source_item(inventory, expected)
            if not src_item:
                continue

            bounds = cell_bounds(TARGET_GRID, 3, 3, r, c)
            dst_center = ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)
            print(f"[>] Добиваю [{r}][{c}] <- '{expected}'")
            drag_and_drop(src_item["center"], dst_center)
            src_item["used"] = True


def run_cycle():
    print("\n[!] Запуск цикла сборки...")
    templates = load_templates()
    if not templates:
        print(f"[!] Папка '{TEMPLATES_DIR}' пуста (нужны *.png).")
        return

    print("[*] Эталон:")
    target_matrix = read_grid(REFERENCE_GRID, templates, MATCH_THRESHOLD)
    expected_count = sum(1 for row in target_matrix for cell in row if cell)
    if expected_count == 0:
        print("[!] Эталон не распознан ни в одной клетке — стоп.")
        return

    inventory = analyze_inventory(INVENTORY, templates, INVENTORY_THRESHOLD)
    if not inventory:
        print("[!] Инвентарь пуст или шаблоны не совпали.")
        return

    for r in range(3):
        for c in range(3):
            expected = target_matrix[r][c]
            if not expected:
                continue

            bounds = cell_bounds(TARGET_GRID, 3, 3, r, c)
            dst_center = ((bounds[0] + bounds[2]) // 2, (bounds[1] + bounds[3]) // 2)

            for attempt in range(MAX_CELL_RETRIES):
                check_cell = cell_bounds(TARGET_GRID, 3, 3, r, c, pad=3)
                actual_info = identify_item_in_region(check_cell, templates, VERIFY_THRESHOLD)
                if actual_info and actual_info["name"] == expected:
                    break

                src_item = pick_source_item(inventory, expected)
                if not src_item:
                    print(f"[!] Нет предмета '{expected}' для [{r}][{c}]")
                    break

                print(f"[>] [{r}][{c}] <- '{expected}' (попытка {attempt + 1})")
                drag_and_drop(src_item["center"], dst_center)
                src_item["used"] = True
                time.sleep(0.12)

                actual_info = identify_item_in_region(check_cell, templates, VERIFY_THRESHOLD)
                actual_name = actual_info["name"] if actual_info else None
                if actual_name == expected:
                    break
                save_mismatch_debug(r, c, expected, actual_name, check_cell)

    fill_missing_cells(target_matrix, templates)

    print("[*] Финальная проверка сетки перед стартом...")
    actual_matrix = read_grid(TARGET_GRID, templates, VERIFY_THRESHOLD)
    mismatches = [
        (r, c, target_matrix[r][c], actual_matrix[r][c])
        for r in range(3)
        for c in range(3)
        if target_matrix[r][c] and actual_matrix[r][c] != target_matrix[r][c]
    ]

    if mismatches and not CLICK_START_ANYWAY:
        print(f"[!] Расхождений: {len(mismatches)} — 'Начать' не жму, чекай {DEBUG_DIR}.")
        for r, c, exp, got in mismatches:
            print(f"    [{r}][{c}]: ждал '{exp}', вижу '{got}'")
        return

    print("[>] Все клетки совпали, жму Начать...")
    time.sleep(0.2)
    pyautogui.click(int(START_BUTTON[0]), int(START_BUTTON[1]))
    print("========== ЦИКЛ ЗАВЕРШЁН ==========")


def save_debug_screenshots():
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    for name, region in (("reference", REFERENCE_GRID), ("target", TARGET_GRID), ("inventory", INVENTORY)):
        cv2.imwrite(str(DEBUG_DIR / f"{name}.png"), screenshot_region(region))
    print(f"[+] Скриншоты сохранены в '{DEBUG_DIR}'.")


_run_lock = threading.Lock()


def safe_run_cycle():
    if not _run_lock.acquire(blocking=False):
        return
    try:
        run_cycle()
    except Exception as e:
        print(f"[!!] Ошибка: {e}")
    finally:
        _run_lock.release()


def main():
    print("=" * 60)
    print(" Автоматизация «Токарный станок» (v4)")
    print(f" Шаблоны: {TEMPLATES_DIR}")
    print(" Numpad 0 — debug скриншоты | Numpad 1 — собрать")
    print("=" * 60)

    keyboard.add_hotkey("num 0", save_debug_screenshots)
    keyboard.add_hotkey("num 1", safe_run_cycle)

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n[*] Выход...")
    finally:
        keyboard.unhook_all_hotkeys()


if __name__ == "__main__":
    main()