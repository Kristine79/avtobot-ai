/* Local-only manual annotation tool for AvtoBot P0.7.2 final holdout.
 * No external API calls. Never displays model predictions.
 * Exports JSON in the existing benchmark format (canonical English enum values)
 * while UI labels/explanations are in Russian.
 */
(() => {
  "use strict";

  const DEFAULT_PARTS = [
    "front_bumper", "back_bumper", "hood", "front_glass", "back_glass",
    "front_light", "back_light", "front_door", "back_door", "wheel",
    "mirror", "trunk_or_tailgate", "fender",
  ];
  const DEFAULT_TYPES = [
    "scratch", "dent", "crack", "breakage", "crushed", "paint_damage", "unknown",
    "glass_shatter", "lamp_broken", "tire_flat",
  ];
  const PART_LABELS = {
    front_bumper: "передний бампер",
    back_bumper: "задний бампер",
    hood: "капот",
    front_glass: "лобовое стекло",
    back_glass: "заднее стекло",
    front_light: "фара / передний фонарь",
    back_light: "задний фонарь",
    front_door: "передняя дверь",
    back_door: "задняя дверь",
    trunk_or_tailgate: "крышка багажника / задняя дверь",
    fender: "крыло (переднее или заднее)",
    wheel: "колесо",
    mirror: "зеркало",
    roof: "крыша",
  };
  const TYPE_DEFS = [
    { value: "scratch", label: "Царапина", desc: "Тонкое поверхностное повреждение ЛКП: след от трения, потёртость." },
    { value: "dent", label: "Вмятина", desc: "Локальное вдавливание панели без разрыва материала." },
    { value: "crack", label: "Трещина", desc: "Раскол стекла, пластика или корпуса фары без полного разрушения." },
    { value: "breakage", label: "Разрыв", desc: "Разрыв материала, пробой или поломка детали." },
    { value: "crushed", label: "Деформация", desc: "Сильное смятие или изменение формы панели/детали." },
    { value: "paint_damage", label: "Повреждение ЛКП", desc: "Скол краски, отслоение, глубокая потёртость до грунта." },
    { value: "unknown", label: "Другое", desc: "Повреждение видно, но не удаётся уверенно отнести его к типу." },
    { value: "glass_shatter", label: "Разбитое стекло", desc: "Разрушение стекла (лобового, заднего, бокового).", special: true },
    { value: "lamp_broken", label: "Разбитая фара / фонарь", desc: "Разрушен корпус или стекло фары/фонаря.", special: true },
    { value: "tire_flat", label: "Спущенное колесо", desc: "Видимая потеря давления шины.", special: true },
  ];
  const TYPE_LABELS = Object.fromEntries(TYPE_DEFS.map((d) => [d.value, d.label]));
  const TYPE_DESC = Object.fromEntries(TYPE_DEFS.map((d) => [d.value, d.desc]));
  const SEVERITY_LABELS = {
    unknown: "не определена",
    minor: "незначительная (мелкая)",
    moderate: "умеренная",
    severe: "сильная / серьёзная",
  };
  const SIDE_LABELS = {
    unspecified: "не определяется по фото",
    left: "левая сторона автомобиля",
    right: "правая сторона автомобиля",
    front: "передняя часть автомобиля",
    rear: "задняя часть автомобиля",
  };
  const KNOWN_TAGS = [
    ["close_up", "крупный план"],
    ["multiple_damages", "несколько повреждённых деталей"],
    ["reflections", "блики / отражения"],
    ["dirt", "загрязнения"],
    ["minor_damage", "мелкие повреждения"],
    ["severe_damage", "серьёзные повреждения"],
    ["severe_angle", "сложный ракурс"],
    ["partially_visible", "частично видимые детали"],
    ["blur", "размытие"],
    ["low_light", "тёмное фото"],
    ["occluded", "перекрытие / часть детали закрыта"],
  ];

  let manifest = null;
  let state = null;
  let currentIndex = 0;
  let filter = "all";
  let search = "";
  let saveTimer = null;
  let dirty = false;
  let modalOpen = false;
  let zoomLevel = 1;
  let zoomBaseWidth = 800;

  const $ = (id) => document.getElementById(id);
  let toastTimer = null;
  function toast(message) {
    const el = $("toast");
    el.textContent = message;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (el.hidden = true), 3200);
  }

  async function getJson(url) {
    const r = await fetch(url, { cache: "no-store" });
    if (!r.ok) throw new Error(`${url} HTTP ${r.status}`);
    return r.json();
  }

  function normalizeState(serverState, manifestData) {
    const s = JSON.parse(JSON.stringify(serverState || {}));
    s._meta = s._meta || {};
    s._meta.version = s._meta.version || "p07.final_holdout.template.v1";
    if (!Array.isArray(s._meta.allowed_acceptable_damage_types) || !s._meta.allowed_acceptable_damage_types.length) {
      s._meta.allowed_acceptable_damage_types = DEFAULT_TYPES.slice();
    }
    if (!Array.isArray(s._meta.expected_part_groups_vocabulary) || !s._meta.expected_part_groups_vocabulary.length) {
      s._meta.expected_part_groups_vocabulary = DEFAULT_PARTS.slice();
    }
    s.images = s.images || {};
    for (const item of manifestData.images) {
      const id = item.image_id;
      if (!s.images[id]) {
        s.images[id] = {
          image_id: id,
          image_path: item.image_path,
          annotation_status: "pending_manual_review",
          annotator: "",
          annotated_on: "",
          damage_present: null,
          visible_parts: [],
          damages: [],
          difficulty_tags: [],
          uncertainty_notes: "",
          notes: "",
        };
      }
      const rec = s.images[id];
      rec.image_id = id;
      rec.image_path = item.image_path;
      rec.visible_parts = Array.isArray(rec.visible_parts) ? rec.visible_parts : [];
      rec.damages = Array.isArray(rec.damages) ? rec.damages : [];
      rec.difficulty_tags = Array.isArray(rec.difficulty_tags) ? rec.difficulty_tags : [];
      rec.uncertainty_notes = rec.uncertainty_notes || "";
      rec.notes = rec.notes || "";
      if (rec.notes.startsWith("Fill manually by viewing the image")) rec.notes = "";
      rec.annotator = rec.annotator || "";
      rec.annotated_on = rec.annotated_on || "";
      if (typeof rec.damage_present !== "boolean" && rec.damage_present !== null) {
        rec.damage_present = null;
      }
      rec.damages = rec.damages.map((d, idx) => ({
        id: d.id || `d${idx + 1}`,
        description: d.description || "",
        acceptable_damage_types: Array.isArray(d.acceptable_damage_types) ? d.acceptable_damage_types : [],
        expected_part_groups: Array.isArray(d.expected_part_groups) ? d.expected_part_groups : [],
        visible_severity: d.visible_severity || "unknown",
        side: d.side || "unspecified",
        visible_damage: d.visible_damage !== false,
        notes: d.notes || "",
      }));
    }
    return s;
  }

  function partsVocabulary() {
    const base = state._meta.expected_part_groups_vocabulary || DEFAULT_PARTS;
    return [...new Set([...base, ...DEFAULT_PARTS])];
  }
  function typesVocabulary() {
    const base = state._meta.allowed_acceptable_damage_types || DEFAULT_TYPES;
    return [...new Set([...base, ...DEFAULT_TYPES])];
  }
  function partLabel(part) {
    return PART_LABELS[part] || part;
  }
  function imageIds() {
    return manifest.images.map((x) => x.image_id);
  }
  function currentId() {
    return imageIds()[currentIndex];
  }
  function currentRecord() {
    return state.images[currentId()];
  }
  function hasTag(rec, tag) {
    return (rec.difficulty_tags || []).includes(tag);
  }
  function presenceMode(rec) {
    if (rec.damage_present === true) return "yes";
    if (rec.damage_present === false) return "no";
    if (hasTag(rec, "insufficient_info")) return "insufficient";
    if (hasTag(rec, "uncertain")) return "uncertain";
    return null;
  }

  function isDamageComplete(d) {
    return (
      Array.isArray(d.acceptable_damage_types) && d.acceptable_damage_types.length > 0 &&
      Array.isArray(d.expected_part_groups) && d.expected_part_groups.length > 0
    );
  }

  function recIssues(rec) {
    const issues = [];
    if (rec.damage_present === null) {
      if (hasTag(rec, "insufficient_info")) issues.push("отмечено «Недостаточно информации» — нужно дополнительное фото или решение");
      else if (hasTag(rec, "uncertain")) issues.push("отмечено «Не уверена» — выберите «Есть» или «Нет» для финального экспорта");
      else issues.push("не выбрано наличие повреждений");
    }
    if (rec.damage_present === true) {
      if (!rec.damages.length) issues.push("добавьте хотя бы одно повреждение");
      else {
        rec.damages.forEach((d, i) => {
          if (!isDamageComplete(d)) issues.push(`повреждение d${i + 1}: выберите тип и деталь`);
        });
      }
    }
    if (rec.damage_present === false && rec.damages.length) {
      issues.push("выбрано «нет повреждений», но добавлены повреждения");
    }
    if (!rec.visible_parts || rec.visible_parts.length === 0) issues.push("отметьте хотя бы одну видимую деталь");
    return issues;
  }

  function isComplete(rec) {
    return recIssues(rec).length === 0;
  }

  function recTouched(rec) {
    return (
      rec.damage_present !== null ||
      (rec.visible_parts || []).length > 0 ||
      (rec.damages || []).length > 0 ||
      (rec.difficulty_tags || []).length > 0 ||
      Boolean(rec.uncertainty_notes) ||
      Boolean(rec.notes) ||
      Boolean(rec.annotator)
    );
  }

  function updateDerivedStatuses() {
    for (const id of imageIds()) {
      const rec = state.images[id];
      if (!isComplete(rec)) {
        rec.annotation_status = recTouched(rec) ? "in_progress" : "pending_manual_review";
      } else {
        rec.annotation_status = "completed";
      }
      if (rec.annotation_status !== "pending_manual_review" && !rec.annotated_on) {
        rec.annotated_on = new Date().toISOString().slice(0, 10);
      }
    }
  }

  function statusBadge(rec) {
    if (recTouched(rec)) {
      if (hasTag(rec, "insufficient_info")) return ["uncertain", "мало данных"];
      if (hasTag(rec, "uncertain")) return ["uncertain", "не уверена"];
    }
    if (isComplete(rec)) return ["done", "готово"];
    if (recTouched(rec)) return ["progress", "в работе"];
    return ["", "не начато"];
  }

  function renderSidebar() {
    updateDerivedStatuses();
    const list = $("imageList");
    list.innerHTML = "";
    let shown = 0;
    imageIds().forEach((id, idx) => {
      const rec = state.images[id];
      const complete = isComplete(rec);
      if (filter === "done" && !complete) return;
      if (filter === "todo" && complete) return;
      if (search && !id.toLowerCase().includes(search.toLowerCase())) return;
      shown += 1;
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "list-item" + (idx === currentIndex ? " active" : "");
      btn.addEventListener("click", () => {
        currentIndex = idx;
        renderAll();
      });
      const num = document.createElement("span");
      num.className = "item-num"; num.textContent = String(idx + 1);
      const label = document.createElement("span");
      label.className = "item-id"; label.textContent = `${idx + 1}. ${id}`; label.title = id;
      const [cls, text] = statusBadge(rec);
      const badge = document.createElement("span");
      badge.className = "badge " + cls; badge.textContent = text;
      btn.append(label, badge);
      list.appendChild(btn);
    });
    if (!shown) {
      const empty = document.createElement("p");
      empty.className = "empty-hint";
      empty.textContent = "Нет фото по фильтру";
      list.appendChild(empty);
    }
  }

  function renderProgress() {
    const ids = imageIds();
    const done = ids.filter((id) => isComplete(state.images[id])).length;
    const touched = ids.filter((id) => recTouched(state.images[id])).length;
    $("progressText").textContent = `${done} / ${ids.length} готово · ${touched} начато`;
    $("progressBar").style.width = ids.length ? `${(done / ids.length) * 100}%` : "0%";
  }

  function makeChip(label, value, checked, onChange, title) {
    const wrap = document.createElement("label");
    wrap.className = "chip";
    if (title) wrap.title = title;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = value;
    input.checked = checked;
    input.addEventListener("change", onChange);
    const span = document.createElement("span");
    span.textContent = label;
    wrap.append(input, span);
    return wrap;
  }

  function makeTypeOption(dmg, def, checked) {
    const wrap = document.createElement("label");
    wrap.className = "type-option" + (def.special ? " special" : "");
    wrap.title = def.desc;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.value = def.value;
    input.checked = checked;
    input.addEventListener("change", (e) => {
      toggleArrayValue(dmg.acceptable_damage_types, def.value, e.target.checked);
      markChanged();
    });
    const text = document.createElement("span");
    const title = document.createElement("strong");
    title.textContent = def.label;
    const desc = document.createElement("small");
    desc.textContent = def.desc;
    text.append(title, desc);
    wrap.append(input, text);
    return wrap;
  }

  function renderVisibleParts(rec) {
    const wrap = $("visibleParts");
    wrap.innerHTML = "";
    const vocab = partsVocabulary();
    const known = new Set(vocab);
    const extras = (rec.visible_parts || []).filter((p) => !known.has(p));
    for (const part of vocab) {
      wrap.appendChild(
        makeChip(partLabel(part), part, rec.visible_parts.includes(part), (e) => {
          toggleArrayValue(rec.visible_parts, part, e.target.checked);
          markChanged();
        }, `${partLabel(part)} (${part})`)
      );
    }
    for (const extra of extras) {
      wrap.appendChild(
        makeChip(`другое: ${extra}`, extra, true, (e) => {
          toggleArrayValue(rec.visible_parts, extra, e.target.checked);
          markChanged();
        })
      );
    }
  }

  function toggleArrayValue(arr, value, on) {
    const idx = arr.indexOf(value);
    if (on && idx === -1) arr.push(value);
    if (!on && idx !== -1) arr.splice(idx, 1);
  }

  function renderDamages(rec) {
    const list = $("damagesList");
    list.innerHTML = "";
    const show = rec.damage_present === true;
    $("damagesSection").style.display = rec.damage_present === false ? "none" : "";
    $("addDamageBtn").disabled = !show;
    $("noDamagesHint").hidden = show && rec.damages.length > 0;
    if (rec.damage_present === true && rec.damages.length === 0) {
      $("noDamagesHint").hidden = false;
      $("noDamagesHint").textContent = "Нажмите «+ Добавить повреждение».";
    }
    if (!show) return;
    const vocab = partsVocabulary();
    const vocabSet = new Set(vocab);
    const typeMap = new Map(TYPE_DEFS.map((d) => [d.value, d]));
    const extraTypeValues = typesVocabulary().filter((t) => !typeMap.has(t));

    rec.damages.forEach((dmg, dIdx) => {
      const card = document.createElement("div");
      card.className = "damage-card";
      const head = document.createElement("div");
      head.className = "damage-head";
      const title = document.createElement("span");
      title.className = "damage-title";
      title.textContent = `Повреждение d${dIdx + 1}`;
      const removeBtn = document.createElement("button");
      removeBtn.type = "button";
      removeBtn.className = "btn danger";
      removeBtn.textContent = "Удалить повреждение";
      removeBtn.addEventListener("click", () => {
        rec.damages.splice(dIdx, 1);
        renumberDamages(rec);
        markChanged();
        renderAll();
      });
      head.append(title, removeBtn);

      const descLabel = document.createElement("label");
      descLabel.className = "field-label";
      descLabel.textContent = "Краткое описание видимого повреждения (необязательно)";
      const desc = document.createElement("input");
      desc.type = "text";
      desc.value = dmg.description || "";
      desc.placeholder = "например: царапина в нижней части передней двери";
      desc.addEventListener("input", () => { dmg.description = desc.value; markChanged(); });

      const typeLabel = document.createElement("div");
      typeLabel.className = "field-label";
      typeLabel.textContent = "Тип повреждения (можно выбрать несколько; наведите на вариант для пояснения)";
      const typeGrid = document.createElement("div");
      typeGrid.className = "type-grid";
      for (const def of TYPE_DEFS) {
        typeGrid.appendChild(makeTypeOption(dmg, def, dmg.acceptable_damage_types.includes(def.value)));
      }
      for (const extra of extraTypeValues) {
        typeGrid.appendChild(
          makeTypeOption(
            dmg,
            { value: extra, label: extra, desc: "Дополнительный тип из словаря benchmark." },
            dmg.acceptable_damage_types.includes(extra)
          )
        );
      }

      const partLabelEl = document.createElement("div");
      partLabelEl.className = "field-label";
      partLabelEl.textContent = "Какая деталь повреждена? Можно отметить несколько деталей";
      const partChips = document.createElement("div");
      partChips.className = "chip-grid";
      for (const p of vocab) {
        partChips.appendChild(
          makeChip(partLabel(p), p, dmg.expected_part_groups.includes(p), (e) => {
            toggleArrayValue(dmg.expected_part_groups, p, e.target.checked);
            markChanged();
          }, `${partLabel(p)} (${p})`)
        );
      }
      for (const custom of dmg.expected_part_groups.filter((p) => !vocabSet.has(p))) {
        partChips.appendChild(
          makeChip(`другое: ${custom}`, custom, true, (e) => {
            toggleArrayValue(dmg.expected_part_groups, custom, e.target.checked);
            markChanged();
          })
        );
      }
      const customPartLabel = document.createElement("label");
      customPartLabel.className = "field-label";
      customPartLabel.textContent = "Другая деталь, если её нет в списке (через запятую)";
      const customPart = document.createElement("input");
      customPart.type = "text";
      customPart.placeholder = "например: решётка радиатора, порог";
      customPart.addEventListener("change", () => {
        const vals = customPart.value.split(",").map((s) => s.trim()).filter(Boolean);
        for (let i = dmg.expected_part_groups.length - 1; i >= 0; i--) {
          if (!vocabSet.has(dmg.expected_part_groups[i])) dmg.expected_part_groups.splice(i, 1);
        }
        for (const v of vals) {
          if (!dmg.expected_part_groups.includes(v)) dmg.expected_part_groups.push(v);
        }
        markChanged();
        renderAll();
      });

      const sideLabel = document.createElement("label");
      sideLabel.className = "field-label";
      sideLabel.textContent = "Сторона автомобиля / детали (только если её действительно видно)";
      const side = document.createElement("select");
      for (const [val, text] of Object.entries(SIDE_LABELS)) {
        const opt = document.createElement("option");
        opt.value = val; opt.textContent = text;
        if ((dmg.side || "unspecified") === val) opt.selected = true;
        side.appendChild(opt);
      }
      side.addEventListener("change", () => { dmg.side = side.value; markChanged(); });

      const sevLabel = document.createElement("label");
      sevLabel.className = "field-label";
      sevLabel.textContent = "Приблизительная видимая степень повреждения (субъективно, по фото)";
      const sev = document.createElement("select");
      for (const [val, text] of Object.entries(SEVERITY_LABELS)) {
        const opt = document.createElement("option");
        opt.value = val; opt.textContent = text;
        if ((dmg.visible_severity || "unknown") === val) opt.selected = true;
        sev.appendChild(opt);
      }
      sev.addEventListener("change", () => { dmg.visible_severity = sev.value; markChanged(); });

      const noteLabel = document.createElement("label");
      noteLabel.className = "field-label";
      noteLabel.textContent = "Заметка по этому повреждению (необязательно)";
      const note = document.createElement("input");
      note.type = "text";
      note.value = dmg.notes || "";
      note.addEventListener("input", () => { dmg.notes = note.value; markChanged(); });

      card.append(
        head, descLabel, desc,
        typeLabel, typeGrid,
        partLabelEl, partChips, customPartLabel, customPart,
        sideLabel, side,
        sevLabel, sev,
        noteLabel, note
      );
      list.appendChild(card);
    });
  }

  function renumberDamages(rec) {
    rec.damages.forEach((d, i) => { d.id = `d${i + 1}`; });
  }

  function renderTags(rec) {
    const wrap = $("difficultyTags");
    wrap.innerHTML = "";
    for (const [tag, label] of KNOWN_TAGS) {
      wrap.appendChild(
        makeChip(label, tag, hasTag(rec, tag), (e) => {
          toggleArrayValue(rec.difficulty_tags, tag, e.target.checked);
          markChanged();
        }, tag)
      );
    }
  }

  function renderForm(rec) {
    $("currentId").textContent = currentId();
    $("currentMeta").textContent = `${currentIndex + 1} из ${imageIds().length} · файл: ${rec.image_path}`;
    const src = `/api/image/${encodeURIComponent(currentId())}`;
    $("photo").src = src;
    $("openOriginal").href = src;
    document.querySelectorAll('input[name="presence"]').forEach((r) => {
      r.checked = r.value === presenceMode(rec);
    });
    renderVisibleParts(rec);
    const vocab = new Set(partsVocabulary());
    $("extraVisibleParts").value = rec.visible_parts.filter((p) => !vocab.has(p)).join(", ");
    renderDamages(rec);
    renderTags(rec);
    $("uncertainCheck").checked = hasTag(rec, "uncertain");
    $("uncertaintyNotes").value = rec.uncertainty_notes || "";
    $("notes").value = rec.notes || "";
    $("annotator").value = rec.annotator || "";
    const issues = recIssues(rec);
    $("completenessText").textContent = issues.length
      ? `Не завершено: ${issues.join("; ")}.`
      : "Фото размечено полностью.";
    updateExportAvailability();
  }

  function updateExportAvailability() {
    const allComplete = imageIds().every((id) => isComplete(state.images[id]));
    const confirmed = $("confirmManual").checked;
    $("exportBtn").disabled = !(allComplete && confirmed);
    $("confirmManual").disabled = !allComplete;
    $("saveStatus").textContent = dirty ? "Есть несохранённые изменения…" : "Сохранено";
  }

  function renderAll() {
    renderSidebar();
    renderProgress();
    renderForm(currentRecord());
  }

  function markChanged() {
    dirty = true;
    updateDerivedStatuses();
    renderSidebar();
    renderProgress();
    const rec = currentRecord();
    const issues = recIssues(rec);
    $("completenessText").textContent = issues.length
      ? `Не завершено: ${issues.join("; ")}.`
      : "Фото размечено полностью.";
    updateExportAvailability();
    scheduleSave();
  }

  function stateForSave(verified = false) {
    updateDerivedStatuses();
    const copy = JSON.parse(JSON.stringify(state));
    const allComplete = imageIds().every((id) => isComplete(copy.images[id]));
    if (verified && allComplete) {
      copy._meta.status = "manually_verified";
      copy._meta.verified_utc = new Date().toISOString();
      copy._meta.manual_review_confirmed = true;
      for (const id of imageIds()) {
        copy.images[id].annotation_status = "manually_verified";
        if (!copy.images[id].annotated_on) copy.images[id].annotated_on = new Date().toISOString().slice(0, 10);
      }
    } else {
      copy._meta.status = allComplete ? "completed_pending_verification" : "in_progress";
      for (const id of imageIds()) {
        const rec = copy.images[id];
        rec.annotation_status = isComplete(rec)
          ? "completed"
          : recTouched(rec)
          ? "in_progress"
          : "pending_manual_review";
      }
    }
    return copy;
  }

  async function saveNow(verified = false) {
    updateDerivedStatuses();
    const payload = stateForSave(verified);
    const r = await fetch("/api/save", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!r.ok) throw new Error(`save failed HTTP ${r.status}: ${await r.text()}`);
    const data = await r.json();
    dirty = false;
    $("saveStatus").textContent = "Сохранено " + new Date().toLocaleTimeString();
    return data;
  }

  function scheduleSave() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      try {
        await saveNow(false);
      } catch (err) {
        $("saveStatus").textContent = "Ошибка сохранения (локально не потеряно)";
        try { localStorage.setItem("p071_annotation_state_backup", JSON.stringify(stateForSave(false))); } catch (_) {}
      }
    }, 700);
  }

  async function downloadState(filename) {
    const r = await fetch("/api/export", { cache: "no-store" });
    if (!r.ok) throw new Error(`export HTTP ${r.status}`);
    const blob = await r.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  /* ---------- Zoom modal ---------- */
  function applyZoom() {
    const img = $("zoomImage");
    const width = Math.max(100, Math.round(zoomBaseWidth * zoomLevel));
    img.style.width = width + "px";
    img.style.height = "auto";
    $("zoomValue").textContent = `${Math.round(zoomLevel * 100)}%`;
  }

  function openZoom() {
    const rec = currentRecord();
    const src = `/api/image/${encodeURIComponent(currentId())}`;
    $("zoomTitle").textContent = `${currentId()} — увеличенный просмотр`;
    const img = $("zoomImage");
    img.onload = () => {
      const maxW = Math.max(300, window.innerWidth * 0.92);
      zoomBaseWidth = Math.min(img.naturalWidth || 1000, maxW);
      zoomLevel = 1;
      applyZoom();
    };
    img.src = src;
    $("zoomModal").hidden = false;
    modalOpen = true;
    document.body.classList.add("modal-open");
  }

  function closeZoom() {
    $("zoomModal").hidden = true;
    modalOpen = false;
    document.body.classList.remove("modal-open");
  }

  function bindZoomEvents() {
    $("zoomOpenBtn").addEventListener("click", openZoom);
    $("photo").addEventListener("click", openZoom);
    $("zoomCloseBtn").addEventListener("click", closeZoom);
    $("zoomModal").addEventListener("click", (e) => {
      if (e.target === $("zoomModal")) closeZoom();
    });
    $("zoomInBtn").addEventListener("click", () => {
      zoomLevel = Math.min(6, zoomLevel + 0.25);
      applyZoom();
    });
    $("zoomOutBtn").addEventListener("click", () => {
      zoomLevel = Math.max(0.5, zoomLevel - 0.25);
      applyZoom();
    });
    $("zoomFitBtn").addEventListener("click", () => {
      const img = $("zoomImage");
      const maxW = Math.max(300, window.innerWidth * 0.92);
      zoomBaseWidth = Math.min(img.naturalWidth || 1000, maxW);
      zoomLevel = 1;
      applyZoom();
    });
    $("zoomStage").addEventListener("wheel", (e) => {
      e.preventDefault();
      zoomLevel = Math.min(6, Math.max(0.5, zoomLevel + (e.deltaY < 0 ? 0.2 : -0.2)));
      applyZoom();
    }, { passive: false });
    document.addEventListener("keydown", (e) => {
      if (e.key === "Escape" && modalOpen) closeZoom();
    });
  }

  function bindStaticEvents() {
    document.querySelectorAll('input[name="presence"]').forEach((radio) => {
      radio.addEventListener("change", () => {
        const rec = currentRecord();
        const val = radio.value;
        if (val === "yes") {
          rec.damage_present = true;
          removeTag(rec, "uncertain");
          removeTag(rec, "insufficient_info");
          if (!rec.damages.length) {
            rec.damages.push({
              id: "d1", description: "", acceptable_damage_types: [],
              expected_part_groups: [], visible_severity: "unknown",
              side: "unspecified", visible_damage: true, notes: "",
            });
          }
        } else if (val === "no") {
          rec.damage_present = false;
          rec.damages = [];
          removeTag(rec, "uncertain");
          removeTag(rec, "insufficient_info");
        } else if (val === "uncertain") {
          rec.damage_present = null;
          removeTag(rec, "insufficient_info");
          if (!rec.difficulty_tags.includes("uncertain")) rec.difficulty_tags.push("uncertain");
        } else {
          rec.damage_present = null;
          removeTag(rec, "uncertain");
          if (!rec.difficulty_tags.includes("insufficient_info")) rec.difficulty_tags.push("insufficient_info");
        }
        markChanged();
        renderAll();
      });
    });

    $("extraVisibleParts").addEventListener("change", () => {
      const rec = currentRecord();
      const vocab = new Set(partsVocabulary());
      const vals = $("extraVisibleParts").value.split(",").map((s) => s.trim()).filter(Boolean);
      rec.visible_parts = rec.visible_parts.filter((p) => vocab.has(p));
      for (const v of vals) if (!rec.visible_parts.includes(v)) rec.visible_parts.push(v);
      markChanged();
      renderAll();
    });

    $("addDamageBtn").addEventListener("click", () => {
      const rec = currentRecord();
      if (rec.damage_present !== true) return;
      rec.damages.push({
        id: `d${rec.damages.length + 1}`, description: "",
        acceptable_damage_types: [], expected_part_groups: [],
        visible_severity: "unknown", side: "unspecified",
        visible_damage: true, notes: "",
      });
      markChanged();
      renderAll();
    });

    $("uncertainCheck").addEventListener("change", (e) => {
      const rec = currentRecord();
      toggleArrayValue(rec.difficulty_tags, "uncertain", e.target.checked);
      if (e.target.checked && rec.damage_present === null) {
        removeTag(rec, "insufficient_info");
      }
      markChanged();
      renderAll();
    });

    $("uncertaintyNotes").addEventListener("input", (e) => {
      currentRecord().uncertainty_notes = e.target.value;
      markChanged();
    });
    $("notes").addEventListener("input", (e) => {
      currentRecord().notes = e.target.value;
      markChanged();
    });
    $("annotator").addEventListener("input", (e) => {
      currentRecord().annotator = e.target.value;
      markChanged();
    });

    $("saveBtn").addEventListener("click", async () => {
      try {
        await saveNow(false);
        toast("Прогресс сохранён на локальном сервере");
      } catch (err) {
        toast("Ошибка сохранения: " + err.message);
      }
    });

    $("confirmManual").addEventListener("change", updateExportAvailability);

    $("exportDraftBtn").addEventListener("click", async () => {
      try {
        await saveNow(false);
        await downloadState("final_holdout_annotations_draft.json");
        $("exportStatus").textContent = "Черновик JSON сохранён и скачан (статус in_progress).";
        toast("Черновик JSON скачан");
      } catch (err) {
        $("exportStatus").textContent = "Ошибка экспорта черновика: " + err.message;
      }
    });

    $("exportBtn").addEventListener("click", async () => {
      if ($("exportBtn").disabled) return;
      try {
        await saveNow(true);
        await downloadState("final_holdout_annotations.json");
        $("exportStatus").textContent = "Финальный JSON сохранён локально и скачан.";
        $("saveStatus").textContent = "Разметка зафиксирована (manually_verified)";
        toast("Экспорт финального JSON выполнен");
      } catch (err) {
        $("exportStatus").textContent = "Ошибка экспорта: " + err.message;
      }
    });

    $("prevBtn").addEventListener("click", () => {
      if (currentIndex > 0) { currentIndex -= 1; renderAll(); }
    });
    $("nextBtn").addEventListener("click", () => {
      if (currentIndex < imageIds().length - 1) { currentIndex += 1; renderAll(); }
    });
    $("searchInput").addEventListener("input", (e) => {
      search = e.target.value.trim();
      renderSidebar();
    });
    document.querySelectorAll(".filter").forEach((btn) => {
      btn.addEventListener("click", () => {
        filter = btn.dataset.filter;
        document.querySelectorAll(".filter").forEach((b) => b.classList.toggle("active", b === btn));
        renderSidebar();
      });
    });
    window.addEventListener("beforeunload", (e) => {
      if (dirty) {
        e.preventDefault();
        e.returnValue = "";
      }
    });
    document.addEventListener("keydown", (e) => {
      if (modalOpen) return;
      if (e.target.matches("input, textarea, select")) return;
      if (e.key === "ArrowLeft" && currentIndex > 0) { currentIndex -= 1; renderAll(); }
      if (e.key === "ArrowRight" && currentIndex < imageIds().length - 1) { currentIndex += 1; renderAll(); }
    });
    bindZoomEvents();
  }

  function removeTag(rec, tag) {
    const idx = rec.difficulty_tags.indexOf(tag);
    if (idx !== -1) rec.difficulty_tags.splice(idx, 1);
  }

  async function init() {
    try {
      manifest = await getJson("/api/manifest");
      const serverState = await getJson("/api/state");
      state = normalizeState(serverState, manifest);
      const firstTodo = manifest.images.findIndex((item) => !isComplete(state.images[item.image_id]));
      currentIndex = firstTodo >= 0 ? firstTodo : 0;
      bindStaticEvents();
      renderAll();
      $("saveStatus").textContent = "Загружено";
    } catch (err) {
      $("saveStatus").textContent = "Ошибка загрузки";
      document.querySelector(".main").innerHTML =
        `<div class="viewer-card"><h2>Не удалось загрузить инструмент</h2><p class="muted">${String(err.message || err)}</p><p class="muted">Запустите: python scripts/serve_annotation_tool.py</p></div>`;
    }
  }

  init();
})();
