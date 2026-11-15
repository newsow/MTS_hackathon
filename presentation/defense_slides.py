"""Content and layouts for the thirteen-slide defense; rendered by build_presentation.py."""
import csv
import json
import re
from copy import deepcopy
from io import BytesIO

from pptx import Presentation
from pptx.enum.shapes import MSO_AUTO_SHAPE_TYPE as SHAPE
from pptx.opc.constants import CONTENT_TYPE as CT, RELATIONSHIP_TYPE as RT
from pptx.opc.packuri import PackURI
from pptx.parts.slide import SlideLayoutPart
from pptx.oxml.xmlchemy import OxmlElement
from pptx.oxml.ns import qn
from pptx.util import Inches


TIMINGS = [10, 20, 25, 25, 50, 25, 30, 30, 50, 40, 40, 60, 15]


def build_slides(pr, config, api):
    here = api["HERE"]
    text, rect, base, note = (api[k] for k in ("text", "rect", "base", "note"))
    rgb, replace = api["rgb"], api["replace_template_text"]
    red, black, white, light, line = "FF0032", "171717", "FFFFFF", "F5F5F5", "E7E7E7"
    grey = "606060"
    speech = re.findall(r"## (\d+\. .*?)\n(.*?)(?=\n## |\n---|\Z)",
                        (here / "speaker_notes.md").read_text(), re.S)
    assert len(speech) == len(TIMINGS)
    # Reuse embedded originals without storing loose face photos or photo archives.
    embedded_photos = {}
    previous_deck = api["OUT"].with_suffix(".pptx")
    if previous_deck.is_file():
        previous = Presentation(previous_deck)
        embedded_photos = {
            shape.name: shape.image.blob
            for slide in previous.slides for shape in slide.shapes
            if shape.name.startswith("Фото — ") and hasattr(shape, "image")
        }

    def attach(slide, n, sources, author=""):
        note(slide, speech[n - 1][1].strip(), sources, author)

    def arrow(slide, x, y, width=.24, height=.23, rotation=0, ink=red):
        sh = slide.shapes.add_shape(SHAPE.CHEVRON, Inches(x), Inches(y), Inches(width), Inches(height))
        sh.rotation = rotation
        sh.fill.solid(); sh.fill.fore_color.rgb = rgb(ink)
        sh.line.fill.background()
        return sh

    def wire(slide, x1, y1, x2, y2, ink="AAAAAA", thickness=.016):
        if abs(y2 - y1) < .001:
            return rect(slide, min(x1, x2), y1, abs(x2 - x1), thickness, ink)
        assert abs(x2 - x1) < .001
        return rect(slide, x1, min(y1, y2), thickness, abs(y2 - y1), ink)

    # 1 — Preserve the recognizable original cover, enlarge the team name.
    for entry in list(pr.slides._sldIdLst)[1:]:
        pr.part.drop_rel(entry.rId)
        pr.slides._sldIdLst.remove(entry)
    cover = pr.slides[0]
    replacements = {
        "ХАКАТОН МТС": "МТС MWS",
        "[Название проекта]": "CompactFact\nExtraction",
        "[Что делает продукт и для кого]": "Факты и состояния объектов\nиз разговоров с поддержкой",
        "[Трек]   /   [Дата]": f"МТС MWS   /   {config['date_label']}",
    }
    for sh in list(cover.shapes):
        if sh.name in {"shape-1", "[Название команды]", "Хакатон МТС", "Неофициальный шаблон команды"}:
            sh._element.getparent().remove(sh._element)
        elif sh.name in replacements:
            replace(sh, replacements[sh.name])
    text(cover, "Команда: Умственно усталые", .70, 6.38, 10.5, .64, 32, True, white)
    attach(cover, 1, "docs/Кейс_CompactFactExtraction.pdf; сведения команды.")

    # 2 — Clear hierarchy: names bold, descriptions larger and regular grey.
    s = base("Кто работал над решением", 2)
    for i, member in enumerate(config["members"]):
        x, w = .667 + i * 3.067, 2.8
        rect(s, x, 1.60, w, 2.50, light, name=f"photo-frame-{i + 1}")
        text(s, member["name"], x, 4.30, w, .82, 25, True)
        text(s, member["role"], x, 5.23, w, .36, 18, ink=red)
        text(s, member["work"], x, 5.79, w, 1.46, 18, ink=grey, wrap=True, leading=1.14)
        ph = rect(s, x, 1.60, w, 2.50, None, name=f"Фото — {member['name'].replace(chr(10), ' ')}")
        elem = OxmlElement("p:ph"); elem.set("type", "pic"); elem.set("idx", str(30 + i))
        ph._element.nvSpPr.nvPr.append(elem)
    layout_xml = deepcopy(pr.slide_layouts[5]._element)
    layout_xml.cSld.set("name", "Команда — четыре фотографии")
    for ph in s.placeholders:
        layout_xml.spTree.insert_element_before(deepcopy(ph._element), "p:extLst")
    master = pr.slide_masters[0]
    photo_layout = SlideLayoutPart(PackURI("/ppt/slideLayouts/slideLayout7.xml"),
                                  CT.PML_SLIDE_LAYOUT, pr.part.package, layout_xml)
    photo_layout.relate_to(master.part, RT.SLIDE_MASTER)
    layout_rid = master.part.relate_to(photo_layout, RT.SLIDE_LAYOUT)
    ids = master.slide_layouts._sldLayoutIdLst
    entry = OxmlElement("p:sldLayoutId")
    entry.set("id", str(max(int(e.get("id")) for e in ids) + 1)); entry.set(qn("r:id"), layout_rid)
    ids.append(entry)
    old = next(rid for rid, rel in s.part.rels.items() if rel.reltype == RT.SLIDE_LAYOUT)
    s.part.drop_rel(old); s.part.relate_to(photo_layout, RT.SLIDE_LAYOUT)
    for ph, member in zip(list(s.placeholders), config["members"]):
        photo_name = f"Фото — {member['name'].replace(chr(10), ' ')}"
        photo_path = here / member["photo"]
        if photo_path.exists():
            photo_source = str(photo_path)
        else:
            if photo_name not in embedded_photos:
                raise FileNotFoundError(
                    f"Нет фото {photo_name}: восстановите готовый PPTX или файл {member['photo']}"
                )
            photo_source = BytesIO(embedded_photos[photo_name])
        picture = ph.insert_picture(photo_source)
        picture.name = photo_name
        iw, ih = picture.image.size
        left, top, width = member["photo_crop_px"]
        height = width * picture.height / picture.width
        assert 0 <= left < left + width <= iw and 0 <= top < top + height <= ih
        picture.crop_left = left / iw; picture.crop_top = top / ih
        picture.crop_right = 1 - (left + width) / iw; picture.crop_bottom = 1 - (top + height) / ih
    attach(s, 2, "Состав и вклад по последнему уточнению Егора; оригиналы фото встроены в PPTX.")

    # 3 — Editable landscape interpretation of the team's experiment tree.
    s = base("Ход решения", 3)
    text(s, "Подготовка V1–V5 → обучение → конвертер → API", .70, 1.45, 11.95, .42, 23, ink=grey)

    def tree_node(x, y, w, label, fill=light, size=18, chosen=False, rejected=False):
        if rejected:
            fill = "F0EBEB"
            label = "× " + label
        rect(s, x, y, w, .46, fill)
        text(s, label, x + .12, y + .115, w - .24, .32, size, chosen,
             white if fill in (red, black) else grey)

    # Shared base branches; the individual runs read as the breadth of the work.
    wire(s, 2.50, 2.21, 2.77, 2.21)
    wire(s, 2.77, 2.21, 2.77, 6.45)
    branches = [(1.98, "R1f · LoRA / V1 / JSON"),
                (2.58, "R2f · LoRA / V2 / JSON"),
                (3.18, "R3f · LoRA / V3 / JSON"),
                (4.08, "R4 · LoRA / V3 / строки"),
                (4.68, "N03–N05 · оптимизаторы"),
                (5.28, "N06 и Full FT · V3 / V4"),
                (6.22, "LoRA · V4 / строки")]
    for y, _ in branches:
        wire(s, 2.77, y + .23, 3.04, y + .23)
    # Branches continued from earlier checkpoints.
    wire(s, 6.59, 3.41, 7.01, 3.41)
    wire(s, 7.01, 3.15, 7.01, 3.75)
    wire(s, 7.01, 3.15, 7.41, 3.15)
    wire(s, 7.01, 3.75, 7.41, 3.75)
    wire(s, 6.59, 4.31, 7.41, 4.31)
    wire(s, 6.59, 5.51, 7.41, 5.51, red)
    wire(s, 10.03, 5.74, 10.03, 5.98)
    wire(s, 8.64, 5.98, 11.41, 5.98)
    wire(s, 8.64, 5.98, 8.64, 6.08)
    wire(s, 11.41, 5.98, 11.41, 6.08)
    wire(s, 6.59, 6.45, 7.00, 6.45)
    wire(s, 7.00, 6.45, 7.00, 6.99)
    wire(s, 7.00, 6.99, 7.41, 6.99)
    wire(s, 2.50, 6.99, 3.04, 6.99)

    tree_node(.70, 1.98, 1.80, "Qwen3-0.6B", black, 17)
    for y, label in branches:
        tree_node(3.04, y, 3.55, label, size=16.5 if "оптимизаторы" in label else 17,
                  rejected="оптимизаторы" in label)
    tree_node(7.41, 2.92, 5.24, "N01 · продолжение на V3")
    tree_node(7.41, 3.52, 5.24, "N02 · продолжение на V4")
    tree_node(7.41, 4.08, 5.24, "LoRA + конвертер · V4")
    text(s, "ИТОГОВЫЙ ВЫБОР", 7.55, 4.90, 5.0, .29, 16, ink=red)
    tree_node(7.41, 5.28, 5.24, "Full FT + конвертер · V4 · 3 эпохи", red, 19, True)
    tree_node(7.41, 6.08, 2.47, "+1 эпоха V4", size=17, rejected=True)
    tree_node(10.18, 6.08, 2.47, "+1 эпоха V5", size=17, rejected=True)
    tree_node(7.41, 6.76, 5.24, "LoRA + конвертер · +1 эпоха V5", size=17, rejected=True)
    tree_node(.70, 6.76, 1.80, "Qwen2.5-1.5B", black, 15.5)
    tree_node(3.04, 6.76, 3.55, "N07 · LoRA / V3 / JSON", size=17, rejected=True)
    rect(s, .70, 3.37, 1.80, 1.00, "F0EBEB")
    text(s, "× DPO /\nTAB-PO", .83, 3.54, 1.55, .65, 18, ink=grey, leading=1.25)
    text(s, "× — не вошло\nв решение", .73, 4.70, 1.99, .77, 18, ink=grey, leading=1.3)
    attach(s, 3, "presentation/images/Tree.jpg; docs/RUN_MAP.md; уточнение команды о V4/V5.",
           "Схема обобщает Tree.jpg без переноса его F1. Крестик означает: конкретный проверенный рецепт не включён, а не общий вывод о методе. N08 не оценён в переданном архиве и не назван неудачным. Ветка Full FT объединяет проверки рецепта V3/V4, не означает перенос весов N06. Результат LoRA +1 V5 приведён на Tree.jpg. Подробности и отдельные протоколы — failed_experiments/README.md.")

    # 4 — Explain the task before showing its measured result.
    s = base("Из разговора — история состояния", 4)
    text(s, "Один объект · несколько моментов времени", .70, 1.49, 11.95, .43, 23, ink=grey)
    rect(s, .70, 2.26, 5.15, 3.24, light)
    text(s, "Разговор с поддержкой", .97, 2.52, 4.62, .43, 23, True)
    text(s, "«Вчера интернет не работал.\nСегодня связь восстановили.\nТеперь всё работает»." , .97, 3.30, 4.62, 1.62, 24, ink=grey, leading=1.3)
    arrow(s, 6.12, 3.67, .34, .38)
    for y, date, value, current in [(2.40, "Вчера", "Не работает", False),
                                    (4.08, "Сегодня", "Работает", True)]:
        rect(s, 6.91, y, 5.74, 1.25, red if current else light)
        text(s, date, 7.16, y + .20, 5.24, .35, 20, ink=white if current else grey)
        text(s, value, 7.16, y + .67, 5.24, .43, 27, current, white if current else black)
    text(s, "Сохраняем и историю, и актуальное состояние", .70, 6.36, 11.95, .53, 29)
    attach(s, 4, "docs/Кейс_CompactFactExtraction.pdf; иллюстративный пример задачи.",
           "Учебный пример, не цитата из реального обращения и не новый замер модели.")

    with (here / "data/metrics_comparison.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = {r["experiment_id"]: r for r in csv.DictReader(stream)}
    final_report = json.loads((here / "data/final_model_report.json").read_text())
    candidate, baseline = final_report["metrics"], metrics["GLM-5.3"]

    # 5 — Six paired bars on a common, zero-based percentage scale.
    s = base("Сравнение моделей", 5)
    rect(s, .70, 1.60, .22, .22, red)
    text(s, "Наша Qwen3-0.6B · Full FT / V4 / строки", 1.04, 1.56, 7.35, .39, 21)
    rect(s, 8.34, 1.60, .22, .22, "B5B5B5")
    text(s, "GLM-5.3 · zero-shot", 8.68, 1.56, 3.97, .39, 21, ink=grey)
    comparisons = [("fact_f1", "Fact F1"), ("fact_precision", "Precision"),
                   ("fact_recall", "Recall"), ("temporal_recall", "Temporal"),
                   ("state_accuracy", "State"), ("grounding_turn", "Grounding")]
    for i, (key, label) in enumerate(comparisons):
        x = .70 + (i % 3) * 4.13
        y = 2.42 + (i // 3) * 1.74
        text(s, label, x, y, 3.65, .39, 23, key == "fact_f1")
        for dy, row, ink, tag in [(.57, candidate, red, "FT_converter_V4_3ep"), (.99, baseline, "B5B5B5", "GLM-5.3")]:
            v = float(row[key]) * 100
            rect(s, x, y + dy + .03, 2.62, .23, "F1F1F1")
            rect(s, x, y + dy + .03, 2.62 * v / 100, .23, ink,
                 name=f"bar-{tag}-{key}")
            text(s, f"{v:.2f}".replace(".", ","), x + 2.78, y + dy - .01, 1.00, .38,
                 21, tag != "GLM-5.3", red if tag != "GLM-5.3" else grey,
                 name=f"metric-{tag}-{key}")
    relative = (float(candidate["fact_f1"]) / float(baseline["fact_f1"]) - 1) * 100
    rect(s, .70, 6.29, 11.95, .81, light)
    text(s, f"Fact F1: +{relative:.1f}% к GLM".replace(".", ",", 1), .94, 6.48, 6.05, .48, 28, True, red)
    text(s, "Gold 2.1 · 383 звонка", 7.08, 6.56, 5.29, .37, 21, ink=grey, align="right")
    attach(s, 5, "data/final_model_report.json — сообщение команды; data/metrics_comparison.csv — GLM.",
           "Все полосы линейны, шкала 0–100%, без обрезки оси. Финальный FT_converter_V4_3ep: v2.1, 383 val; архив не пересчитан локально. F1 +73.6% относительно GLM, +26.21 п.п. Бутстреп по аккаунтам: state CI [+1.04;+10.14] п.п.; temporal CI [−0.42;+10.14] — не заявлять значимое превосходство temporal. Допуск задачи −2 п.п. лежит ниже обоих интервалов.")

    # 6 — Key points first; the next four slides explain them in the same order.
    s = base("Что определяет наш пайплайн", 6)
    points = [("01", "Полное дообучение", "Адаптируем все веса Qwen3-0.6B"),
              ("02", "Данные V4", "316 диалогов со сменой состояния"),
              ("03", "Конвертер", "Компактная запись фактов строками"),
              ("04", "Day offset", "Модель задаёт смещение, код считает дату")]
    for i, (num, title, body) in enumerate(points):
        x, y = .70 + (i % 2) * 6.16, 2.03 + (i // 2) * 2.36
        rect(s, x, y, 5.79, 1.94, light)
        text(s, num, x + .23, y + .25, .62, .38, 21, True, red)
        text(s, title, x + 1.00, y + .24, 4.56, .49, 28, True)
        text(s, body, x + .24, y + 1.00, 5.30, .77, 23, ink=grey, wrap=True)
    attach(s, 6, "Уточнения команды; docs/LINES_FORMAT_METHOD.md; app/service/vendor/dates.py.",
           "Обзор отличительных решений. Далее тот же порядок: Full FT, V4, конвертер, day offset. Вместо прежнего пункта о чекпойнте выделено представление дат.")

    # 7 — Training recipe and measured dev progression, not val model selection.
    s = base("Полное дообучение Qwen3-0.6B", 7)
    rect(s, .70, 2.07, 5.23, 1.31, red)
    text(s, "Все веса Qwen3-0.6B", .97, 2.30, 4.69, .54, 29, True, white)
    text(s, "Full FT с предобученной базы", .97, 2.99, 4.69, .35, 20, ink=white)
    for y, value in [(3.91, "V4 · 4 048 диалогов"), (4.58, "3 эпохи · 759 шагов"),
                     (5.25, "AdamW · lr 2e-5 · cosine"), (5.92, "1 ч 28 мин · V100")]:
        text(s, value, .74, y, 5.15, .45, 24, ink=grey)
    text(s, "Качество на dev по эпохам", 6.65, 1.95, 6.0, .44, 24)
    rect(s, 6.67, 2.64, .19, .19, red)
    text(s, "Fact F1", 6.98, 2.60, 1.76, .35, 19, ink=grey)
    rect(s, 9.24, 2.64, .19, .19, black)
    text(s, "State", 9.55, 2.60, 2.0, .35, 19, ink=grey)
    for i, epoch in enumerate(final_report["dev_by_epoch"]["epoch"]):
        x = 6.85 + i * 1.92
        for j, (key, ink) in enumerate([("fact_f1", red), ("state_accuracy", black)]):
            v = final_report["dev_by_epoch"][key][i]
            bx, h = x + j * .77, v * 3.90
            rect(s, bx, 6.05 - h, .51, h, ink, name=f"dev-{key}-epoch-{epoch}")
            text(s, f"{v*100:.2f}".replace(".", ","), bx - .16, 5.63 - h, .84, .34,
                 17, ink=ink, align="center")
        text(s, f"Эпоха {epoch}", x - .07, 6.35, 1.48, .38, 20, ink=grey, align="center")
    attach(s, 7, "data/final_model_report.json — сообщение команды о FT_converter_V4_3ep.",
           "Dev=194 звонка. Fact F1 54.47→60.64→61.88%, state 49.15→57.68→59.73%; лучший чекпойнт по temporal+state на dev. Валидировать по val заново здесь не запускали. Full FT с предобученной Qwen, без продолжения LoRA N06; переносится рецепт, не веса. 759 шагов, AdamW lr 2e-5 cosine; 88 мин V100, пик 30.5 ГБ. Шкала столбиков начинается с 0.")

    # 8 — Data history stays concise; V4 is the focus of the slide.
    s = base("V4 учит отслеживать смену состояния", 8)
    text(s, "V1 → V2 → V3", .70, 1.75, 4.55, .48, 28)
    text(s, "Короткий JSON\nПравки разметки\nОфициальный Gold 2.1", .70, 2.44, 4.55, 1.22, 22, ink=grey, leading=1.25)
    rect(s, 5.70, 1.78, 6.95, 1.64, red)
    text(s, "+316 диалогов", 5.99, 2.02, 6.37, .70, 39, True, white)
    text(s, "Со сменой состояния объекта", 6.02, 2.90, 6.32, .36, 23, ink=white)
    text(s, "Не работает", .70, 4.12, 3.58, .48, 27, ink=grey)
    arrow(s, 4.47, 4.22, .28, .28)
    text(s, "Восстановили", 5.00, 4.12, 3.58, .48, 27)
    arrow(s, 8.74, 4.22, .28, .28)
    text(s, "Работает", 9.31, 4.12, 3.34, .48, 27, True, red)
    text(s, "История события", .70, 4.89, 6.0, .41, 22, ink=grey)
    text(s, "Актуальное состояние", 8.43, 4.89, 4.22, .41, 22, ink=grey, align="right")
    rect(s, .70, 6.12, 11.95, .93, light)
    text(s, "3 732 исходных + 316 новых = 4 048 диалогов", .94, 6.36, 11.47, .48, 28)
    attach(s, 8, "Сводка V1–V5 от команды; data_cleaned/team_summary.md; deck_config.json.",
           "V4=4048. V5=4237 (+189 ASR, правки 41 факта и 4 состояний), но в выбранный Full FT V4 не входит. Полная история версий сохранена в README и deck_config.json. Иллюстративный пример перехода, не цитата из корпуса.")

    # 9 — Real before/after records, plus a clearly labelled generation estimate.
    s = base("Меньше токенов — быстрее генерация", 9)
    for x, title in [(.70, "Было · JSON"), (6.91, "Стало · строки")]:
        rect(s, x, 1.92, 5.74, 3.43, light)
        text(s, title, x + .26, 2.18, 5.22, .45, 27, True)
    text(s, '[{"t":7,"o":"ticket",\n"on":"заявка","a":"ticket_status",\n"v":"в работе","p":1,\n"from":"d-1","to":null}]',
         .97, 2.98, 5.20, 1.50, 20, ink=grey, leading=1.32)
    text(s, "7|ticket|заявка|ticket_status|в работе|1|d-1|", 7.16, 3.47, 5.23, .43, 17, ink=grey)
    text(s, "242,5 токена", .97, 4.69, 5.20, .47, 27)
    text(s, "157,2 токена", 7.16, 4.69, 5.23, .47, 27, ink=red)
    arrow(s, 6.55, 3.40, .24, .27)
    rect(s, .70, 5.77, 3.60, 1.24, red)
    text(s, "−35%", .94, 5.94, 3.12, .65, 40, True, white)
    text(s, "токенов в ответе", .97, 6.66, 3.05, .31, 19, ink=white)
    text(s, "≈1,54×", 4.73, 5.91, 3.05, .70, 40, True, red)
    text(s, "Оценка ускорения\nгенерации", 4.76, 6.62, 3.24, .65, 18, leading=1.2)
    text(s, "1,55 с/звонок", 8.62, 6.00, 4.03, .57, 29, True)
    text(s, "Пакетный замер · V100\nПакет до 16 звонков", 8.65, 6.62, 3.97, .65, 18, ink=grey, leading=1.2)
    attach(s, 9, "docs/LINES_FORMAT_METHOD.md §3, §8; data/final_model_report.json; app/service/vendor/lines.py.",
           "242.5 и 157.2 — средняя длина целевого ответа train_fit V3. 35.18% меньше токенов. 1.5426× — расчёт для decode при одинаковой скорости токенов/с и пренебрежимо малых фиксированных накладных расходах; не замер latency всего API. Не называть измеренным ускорением. Пример одного и того же факта в двух записях, числа средние по V3, не длина конкретного примера. Отдельный перевод JSON→строки→JSON сохраняет восемь полей. 1.55 с/звонок — фактическое среднее время пакета, делённое на число звонков, V100, batch до 16, финальный Full FT: 151 токен/ответ, 0 parse errors, 0 обрывов. Это не одиночная latency и не парная абляция конвертера.")

    # 10 — Day offset transfers calendar arithmetic to deterministic code.
    s = base("Day offset: даты считает код", 10)
    text(s, "Дата звонка: 16.11.2026", .70, 1.65, 11.95, .44, 25, ink=grey)
    blocks = [(.70, "Реплика", "«Вчера не работал.\nСегодня работает»."),
              (4.84, "Модель", "d-1 → now"),
              (8.98, "Код", "15.11 → 16.11")]
    for x, title, body in blocks:
        rect(s, x, 2.48, 3.67, 2.15, light)
        text(s, title, x + .22, 2.71, 3.23, .43, 23, True)
        text(s, body, x + .22, 3.44, 3.23, .89, 22 if title == "Реплика" else 26,
             ink=red if title == "Модель" else grey, leading=1.25)
    arrow(s, 4.47, 3.48, .24, .27)
    arrow(s, 8.61, 3.48, .24, .27)
    text(s, "d-1 = дата звонка − 1 день", .70, 5.34, 11.95, .54, 31, True, red)
    text(s, "Модель определяет смещение. Код восстанавливает дату.", .70, 6.38, 11.95, .49, 25)
    attach(s, 10, "app/service/vendor/dates.py: date_to_label, label_to_date; assemble.py.",
           "Иллюстрация точных дневных меток now/d±N. label_to_date сохраняет время и timezone started_at; показан день. Поддерживаются также weekdays/week/month. far — отдельная приближённая политика для давних неякорных событий, не распространять утверждение точности на far. Не заявлять измеренный прирост temporal без ablation.")

    # 11 — Both directions of conversion are explicit, input and output differ.
    s = base("Архитектура инференса", 11)
    rect(s, .70, 1.93, 11.95, 4.40, light)
    boxes = [(.95, "FastAPI", "JSON звонка"),
             (3.33, "Конвертер", "Реплики\nв промпт"),
             (5.71, "Наша модель", "Qwen3-0.6B\nФакты строками"),
             (8.09, "Конвертер", "Строки в JSON\nDay offset"),
             (10.47, "Ответ", "Факты, даты\nи источники")]
    for i, (x, title, body) in enumerate(boxes):
        rect(s, x, 2.70, 1.93, .76, red if i in (1, 3) else black)
        text(s, title, x + .09, 2.94, 1.75, .35, 17.5 if i == 2 else 18, True, white, "center")
        text(s, body, x, 3.84, 2.14, .88, 20, ink=grey, leading=1.2)
        if i < 4:
            arrow(s, x + 2.05, 2.97, .20, .22)
    wire(s, 1.90, 4.80, 1.90, 5.84)
    text(s, "Извлекаем очевидные факты кодом", 2.22, 5.33, 6.10, .40, 21, ink=grey)
    wire(s, 1.90, 5.84, 9.055, 5.84)
    wire(s, 9.055, 4.83, 9.055, 5.84)
    arrow(s, 8.96, 4.69, .20, .20, 270)
    attach(s, 11, "app/service/backend.py: build_prompt; engine.py; vendor/lines.py; vendor/assemble.py; compose.yaml.",
           "Входной конвертер — это форматирование JSON звонка в DATE+[idx]O/C промпт, не сериализация звонка в восемь полей факта. Выходной конвертер — from_lines + assemble + даты/говорящие, затем hybrid merge и проверка схемы. Ветка правил показывает передачу исходного транскрипта, не параллельный запуск. Схема режима lines, поддерживаемого сервисом; текущая конфигурация R3f/JSON сама по себе не доказывает подключение финального lines Full FT.")

    # 12 — Focused expansion: Uzbek adapters and a transparent, scoped pilot budget.
    budget = json.loads((here / "language_pilot_budget.json").read_text())
    hours = budget["teacher_gpu_hours_budget"] + budget["student_training_and_evaluation_gpu_hours_budget"]
    rate = (budget["gpu_per_hour_rub"] + budget["vcpu_count"] * budget["vcpu_per_hour_rub"]
            + budget["ram_gb"] * budget["ram_gb_per_hour_rub"] + budget["disk_gb"] * budget["disk_gb_per_hour_rub"]
            + budget["ip_per_hour_rub"])
    compute = hours * rate
    expert = budget["expert_hours"] * budget["assumed_expert_rate_rub"]
    engineering = budget["engineering_hours"] * budget["assumed_engineering_rate_rub"]
    s = base("Новый язык — отдельный адаптер", 12)
    text(s, "Узбекский: план пилота", .70, 1.48, 11.95, .45, 23, ink=grey)
    for y, num, title, detail in [(2.32, "01", "Перевести 4 000 диалогов", "Сохранить факты, роли и даты"),
                                   (3.50, "02", "Добавить 300 реальных звонков", "Псевдоразметка локальным учителем"),
                                   (4.68, "03", "Обучить UZ-адаптер", "100 звонков — отдельная ручная проверка")]:
        rect(s, .70, y, .55, .55, black)
        text(s, num, .70, y + .15, .55, .30, 17, True, white, "center")
        text(s, title, 1.48, y + .02, 6.08, .44, 23)
        text(s, detail, 1.48, y + .59, 6.08, .59, 20, ink=grey, wrap=True)
    rect(s, 8.00, 2.26, 4.65, 1.48, red)
    text(s, "≈36 тыс. руб.", 8.28, 2.50, 4.09, .70, 36, True, white)
    text(s, "Бюджет языкового пилота", 8.28, 3.32, 4.09, .33, 18, ink=white)
    for y, label, amount in [(4.10, "Вычисления · 38 ч", "11,3 тыс. руб."),
                              (4.74, "Эксперт · 8 ч", "8 тыс. руб."),
                              (5.38, "Интеграция · 8 ч", "16 тыс. руб.")]:
        text(s, label, 8.00, y, 2.76, .34, 18, ink=grey)
        text(s, amount, 10.85, y, 1.80, .34, 17, align="right")
    rect(s, .70, 6.37, 11.95, .75, light)
    rect(s, .70, 6.37, .045, .75, red)
    text(s, "Общая база Qwen · адаптер RU / UZ · единая схема фактов", .94, 6.57, 11.48, .43, 23)
    attach(s, 12, "language_pilot_budget.md; https://mws.ru/docs/cloud-platform/about/general/mws-cloud-platform-pricing.html; https://qwenlm.github.io/blog/qwen3/.",
           "Предлагаемый пилот, не проведённый эксперимент. 35 328 ₽ по формуле, округление бюджета до 36 тыс. Ставки MWS проверены 16.11.2026; время/ставки людей — допущения проекта. 4000 переводов+300 pseudo train; 100 manually labelled test отдельно. Горячая смена адаптеров в текущем API не заявляется; language rules тоже адаптируются.")

    # 13 — A clean closing, no footer, tagline or extra captions.
    s = base("", 13, dark=True)
    text(s, "Спасибо\nза внимание!", .70, 1.75, 9.35, 2.41, 62, True, white, leading=1.08)
    text(s, "Вопросы?", .74, 4.88, 8.7, .80, 34, ink=white)
    rect(s, 11.0, 2.0, 1.67, 1.67, white)
    rect(s, 11.0, 2.835, .835, .835, red)
    rect(s, 11.64, 4.02, 1.03, 1.03, black)
    attach(s, 13, "Итоги проекта; вопросы и ответы в questions.md.")

    pr.core_properties.title = "CompactFactExtraction — Умственно усталые"
    pr.core_properties.author = "Команда «Умственно усталые»"
    pr.core_properties.subject = "МТС MWS · защита · 16 ноября 2026"
    pr.core_properties.keywords = "CompactFactExtraction, Qwen3, LoRA, converter, Uzbek"
    return {"timings": TIMINGS, "main_slides": len(TIMINGS),
            "speech_word_count": sum(len(body.split()) for _, body in speech),
            "budget": {"gpu_hours": hours, "vm_hour_rub": rate, "compute_rub": compute,
                       "expert_rub": expert, "engineering_rub": engineering,
                       "total_rub": compute + expert + engineering,
                       "display_rub": budget["display_budget_rub"]}}
