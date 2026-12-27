import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  AlertTriangle,
  Camera,
  CheckCircle2,
  FlaskConical,
  ImagePlus,
  Info,
  Link2,
  Loader2,
  MapPin,
  Plus,
  RefreshCw,
  ShieldAlert,
  Trash2,
  Wrench,
  XCircle,
} from "lucide-react";

/* -------------------------------------------------------------------------- */
/* Types (mirror of python-backend/hybrid_contract.py p10.hybrid.v1)          */
/* -------------------------------------------------------------------------- */

type ClaimStatus = "confirmed" | "probable" | "uncertain" | "rejected";

interface HybridDamage {
  damage_id: string;
  vehicle_part: string;
  part_raw?: string | null;
  part_cv_supported?: boolean;
  damage_type: string;
  side: string;
  severity?: string | null;
  severity_unknown?: boolean;
  bbox_xyxy?: number[] | null;
  mask_present?: boolean;
  confidence_status: ClaimStatus;
  reason_codes?: string[];
  provenance?: Record<string, unknown>;
  evidence?: Record<string, unknown>;
  needs_user_confirmation?: boolean;
  needs_additional_photos?: boolean;
  repair_eligibility?: string;
  repair_cost?: null;
  is_calibrated_probability?: boolean;
  user_status?: string | null;
  user_overrides?: Record<string, unknown> | null;
}

interface HybridPhotoQuality {
  format: string;
  width: number;
  height: number;
  bytes: number;
  quality_gate_ok: boolean;
  warnings: string[];
}

interface HybridPhoto {
  photo_id: string;
  processing_status: string;
  photo_quality?: HybridPhotoQuality | null;
  primary_findings: HybridDamage[];
  additional_candidates: HybridDamage[];
  conflicts: HybridDamage[];
  rejected_candidates: HybridDamage[];
  needs_additional_photos: boolean;
  needs_user_confirmation: boolean;
  processing_errors: string[];
  warnings?: string[];
  uncertainty?: Record<string, unknown>;
  model_versions?: Record<string, unknown>;
}

interface HybridLink {
  link_id: string;
  photo_id_a: string;
  damage_id_a: string;
  photo_id_b: string;
  damage_id_b: string;
  relation: string;
  basis: string[];
  needs_user_decision: boolean;
  user_decision?: string | null;
}

interface HybridSourceAvailability {
  cv_available: boolean;
  llm_available: boolean;
  cv_error?: string | null;
  llm_error?: string | null;
  demo_mode?: boolean;
  demo_source?: string | null;
}

interface HybridAssessment {
  contract_version: string;
  assessment_id: string;
  processing_status: string;
  demo: boolean;
  photos: HybridPhoto[];
  cross_photo_links: HybridLink[];
  source_availability: HybridSourceAvailability;
  needs_additional_photos: boolean;
  needs_user_confirmation: boolean;
  processing_errors: string[];
  warnings?: string[];
  user_review?: Record<string, unknown> | null;
  pricing_prep?: Record<string, any> | null;
}

interface HybridStatus {
  enabled: boolean;
  backend_available?: boolean;
  allowed_modes: string[];
  external_ai_enabled: boolean;
  contract_version?: string;
  pipeline_version?: string;
}

type ReviewActionName =
  | "confirm"
  | "reject"
  | "change_type"
  | "change_part"
  | "change_side"
  | "add_damage"
  | "request_new_photo"
  | "resolve_cross_photo_link";

interface ReviewActionPayload {
  action: ReviewActionName;
  photo_id: string;
  damage_id?: string;
  link_id?: string;
  new_value?: string;
  comment?: string;
  new_damage?: { damage_type: string; vehicle_part: string; side: string };
}

type BucketKey =
  | "primary_findings"
  | "additional_candidates"
  | "conflicts"
  | "rejected_candidates";

/* -------------------------------------------------------------------------- */
/* Russian labels (heuristic statuses, never calibrated probabilities)        */
/* -------------------------------------------------------------------------- */

const MODE_LABELS: Record<string, string> = {
  demo: "Демо (офлайн-кэш)",
  cv_only: "Только CV (локально)",
  hybrid: "Гибрид (CV + Vision LLM)",
};

const PROCESSING_STATUS_LABELS: Record<string, string> = {
  ok: "Анализ завершён",
  partial: "Частичный результат",
  needs_new_photo: "Нужно новое фото",
  demo: "Демо-результат (кэш)",
  failed: "Анализ не выполнен",
};

const PROCESSING_STATUS_CLASSES: Record<string, string> = {
  ok: "bg-green-100 text-green-800 dark:bg-green-900/30 dark:text-green-400",
  partial: "bg-yellow-100 text-yellow-800 dark:bg-yellow-900/30 dark:text-yellow-400",
  needs_new_photo: "bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-400",
  demo: "bg-blue-100 text-blue-800 dark:bg-blue-900/30 dark:text-blue-400",
  failed: "bg-red-100 text-red-800 dark:bg-red-900/30 dark:text-red-400",
};

const CONFIDENCE_LABELS: Record<ClaimStatus, string> = {
  confirmed: "Подтверждено (эвристика)",
  probable: "Вероятно (эвристика)",
  uncertain: "Требует проверки (эвристика)",
  rejected: "Отклонено (эвристика)",
};

const CONFIDENCE_CLASSES: Record<ClaimStatus, string> = {
  confirmed: "bg-green-100 text-green-800 dark:bg-green-900/30 dark:text-green-400",
  probable: "bg-yellow-100 text-yellow-800 dark:bg-yellow-900/30 dark:text-yellow-400",
  uncertain: "bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-400",
  rejected: "bg-red-100 text-red-800 dark:bg-red-900/30 dark:text-red-400",
};

const USER_STATUS_LABELS: Record<string, string> = {
  confirmed_by_user: "Подтверждено пользователем",
  rejected_by_user: "Отклонено пользователем",
  corrected_by_user: "Исправлено пользователем",
  added_by_user: "Добавлено пользователем",
};

const DAMAGE_TYPE_LABELS: Record<string, string> = {
  scratch: "Царапина",
  paint_damage: "Повреждение ЛКП",
  dent: "Вмятина",
  crushed: "Деформация",
  crack: "Трещина",
  glass_shatter: "Разбитое стекло",
  breakage: "Разрушение",
  lamp_broken: "Разбитая фара/фонарь",
  tire_flat: "Пробитое колесо",
  unknown: "Не определено",
};

const PART_LABELS: Record<string, string> = {
  front_bumper: "Передний бампер",
  back_bumper: "Задний бампер",
  hood: "Капот",
  front_glass: "Лобовое стекло",
  back_glass: "Заднее стекло",
  front_light: "Передняя фара",
  back_light: "Задний фонарь",
  front_door: "Передняя дверь",
  back_door: "Задняя дверь",
  trunk_or_tailgate: "Крышка багажника",
  mirror: "Зеркало",
  wheel: "Колесо",
  roof: "Крыша",
  fender: "Крыло",
  unknown: "Не определено",
};

const SIDE_LABELS: Record<string, string> = {
  left: "Слева",
  right: "Справа",
  unspecified: "Сторона не указана",
};

const SEVERITY_LABELS: Record<string, string> = {
  minor: "Незначительная",
  slight: "Незначительная",
  moderate: "Умеренная",
  severe: "Серьёзная",
};

const LINK_BASIS_LABELS: Record<string, string> = {
  same_vehicle_part: "та же деталь кузова",
  same_damage_type: "тот же тип повреждения",
  same_reported_side: "совпадает указанная сторона",
  different_photos_requires_user_decision: "разные фото — требуется решение пользователя",
  no_automatic_damage_merge_or_summing: "автоматическое объединение и суммирование не выполняется",
};

const REPAIR_COST_NOTE = "Стоимость ремонта пока не рассчитана";

function humanizeRaw(value: string): string {
  return value.replace(/_/g, " ");
}

function damageTypeLabel(value: string): string {
  return DAMAGE_TYPE_LABELS[value] || humanizeRaw(value || "unknown");
}

function partLabel(part: string, raw?: string | null): string {
  if (PART_LABELS[part]) return PART_LABELS[part];
  if (raw && raw.trim()) return raw.trim();
  return humanizeRaw(part || "unknown");
}

function sideLabel(side: string): string {
  return SIDE_LABELS[side] || humanizeRaw(side || "unspecified");
}

function severityLabel(damage: HybridDamage): string {
  if (damage.severity_unknown || !damage.severity) return "Не определена";
  return SEVERITY_LABELS[damage.severity] || humanizeRaw(damage.severity);
}

function safeCode(value: unknown, maxLen = 60): string {
  if (typeof value !== "string") return "";
  const trimmed = value.trim();
  if (!/^[A-Za-z0-9_.:-]+$/.test(trimmed)) return "";
  return trimmed.slice(0, maxLen);
}

function describeError(status: number, detail: unknown): string {
  const code = safeCode(detail, 80);
  if (status === 503) return "Экспериментальная гибридная оценка отключена на сервере.";
  if (status === 429)
    return "Слишком много запросов или превышен лимит одновременных анализов. Повторите позже.";
  if (status === 504) return "Превышено время обработки запроса.";
  if (status === 413) return "Фото слишком большое или превышен лимит размера изображения.";
  if (status === 422) {
    if (code.startsWith("photo_")) {
      return "Файл не прошёл проверку: неподдерживаемый формат, повреждённый файл или слишком большое изображение.";
    }
    if (code === "too_many_photos") return "Слишком много фотографий.";
    if (code === "invalid_review_action") return "Некорректное действие исправления.";
    return "Некорректные данные запроса или файл не прошёл проверку.";
  }
  if (status === 401 || status === 403) return "Нет доступа к результату оценки.";
  if (status === 502) return "Python-бэкенд недоступен. Запустите локальный сервис.";
  if (status === 500) return "Внутренняя ошибка обработки. Результат не сформирован.";
  if (code) return `Ошибка запроса (${code}).`;
  return `Ошибка запроса (${status}).`;
}

function validBBox(value: unknown): number[] | null {
  if (!Array.isArray(value) || value.length !== 4) return null;
  if (!value.every((v) => typeof v === "number" && Number.isFinite(v))) return null;
  return value as number[];
}

async function readJson(response: Response): Promise<Record<string, unknown>> {
  try {
    const data: unknown = await response.json();
    if (data && typeof data === "object" && !Array.isArray(data)) {
      return data as Record<string, unknown>;
    }
  } catch {
    /* ignore malformed error bodies */
  }
  return {};
}

/* -------------------------------------------------------------------------- */
/* Small presentational pieces                                                */
/* -------------------------------------------------------------------------- */

function StatusBadge({ status }: { status: string }) {
  return (
    <Badge
      className={`${PROCESSING_STATUS_CLASSES[status] || "bg-muted text-foreground"} no-default-hover-elevate no-default-active-elevate`}
      data-testid="hybrid-processing-status"
      data-status={status}
    >
      {PROCESSING_STATUS_LABELS[status] || humanizeRaw(status)}
    </Badge>
  );
}

function RepairCostNote({ compact = false }: { compact?: boolean }) {
  return (
    <p
      className={compact ? "text-xs text-muted-foreground" : "text-sm font-medium text-muted-foreground"}
      data-testid={compact ? undefined : "hybrid-repair-cost-note"}
    >
      {REPAIR_COST_NOTE}
    </p>
  );
}

interface HybridDamageCardProps {
  damage: HybridDamage;
  bucket: BucketKey;
  photoId: string;
  photoIndex: number;
  itemIndex: number;
  canReview: boolean;
  reviewBusy: boolean;
  onReview: (action: ReviewActionPayload) => Promise<boolean>;
}

function HybridDamageCard({
  damage,
  bucket,
  photoId,
  photoIndex,
  itemIndex,
  canReview,
  reviewBusy,
  onReview,
}: HybridDamageCardProps) {
  const [editing, setEditing] = useState(false);
  const [editType, setEditType] = useState(damage.damage_type);
  const [editPart, setEditPart] = useState(damage.vehicle_part);
  const [editSide, setEditSide] = useState(damage.side || "unspecified");

  useEffect(() => {
    setEditType(damage.damage_type);
    setEditPart(damage.vehicle_part);
    setEditSide(damage.side || "unspecified");
  }, [damage.damage_type, damage.vehicle_part, damage.side]);

  const bbox = validBBox(damage.bbox_xyxy);
  const provenance = damage.provenance || {};
  const cvSources = Array.isArray(provenance.cv_sources) ? provenance.cv_sources : [];
  const llmSources = Array.isArray(provenance.llm_sources) ? provenance.llm_sources : [];
  const isDemoCached = provenance.demo === true || provenance.offline_cache === true;
  const isUserAdded = provenance.source === "user";
  const reasonCodes = (damage.reason_codes || []).filter((c) => typeof c === "string");
  const overrides = damage.user_overrides || null;
  const overrideEntries = overrides
    ? Object.entries(overrides).filter(([key]) => key.startsWith("original_"))
    : [];
  const confidence = (damage.confidence_status || "uncertain") as ClaimStatus;
  const testId = `hybrid-damage-${photoIndex}-${bucket}-${itemIndex}`;

  const saveEdits = async () => {
    const base = { photo_id: photoId, damage_id: damage.damage_id };
    let ok = true;
    if (editSide && editSide !== (damage.side || "unspecified")) {
      ok = await onReview({ action: "change_side", ...base, new_value: editSide });
      if (!ok) return;
    }
    if (editType && editType !== damage.damage_type) {
      ok = await onReview({ action: "change_type", ...base, new_value: editType });
      if (!ok) return;
    }
    const partValue = editPart.trim().toLowerCase().replace(/\s+/g, "_");
    if (partValue && partValue !== damage.vehicle_part) {
      ok = await onReview({ action: "change_part", ...base, new_value: partValue });
      if (!ok) return;
    }
    setEditing(false);
  };

  return (
    <div
      className="rounded-md border p-3 space-y-2"
      data-testid={testId}
      data-confidence={confidence}
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="flex items-start gap-2">
          <div className="p-1.5 rounded-md bg-primary/10">
            <Wrench className="h-4 w-4 text-primary" />
          </div>
          <div>
            <p className="font-medium text-sm" data-testid={`${testId}-type`}>
              {damageTypeLabel(damage.damage_type)}
            </p>
            <p
              className="text-xs text-muted-foreground flex items-center gap-1"
              data-testid={`${testId}-part`}
            >
              <MapPin className="h-3 w-3" />
              {partLabel(damage.vehicle_part, damage.part_raw)}
            </p>
          </div>
        </div>
        <div className="flex flex-wrap gap-1">
          <Badge
            className={`${CONFIDENCE_CLASSES[confidence] || "bg-muted"} no-default-hover-elevate no-default-active-elevate`}
            data-testid={`${testId}-confidence`}
          >
            {CONFIDENCE_LABELS[confidence] || humanizeRaw(confidence)}
          </Badge>
          {damage.user_status && (
            <Badge
              variant="outline"
              data-testid={`${testId}-user-status`}
            >
              {USER_STATUS_LABELS[damage.user_status] || damage.user_status}
            </Badge>
          )}
        </div>
      </div>

      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted-foreground">
        <span data-testid={`${testId}-side`}>Сторона: {sideLabel(damage.side)}</span>
        <span data-testid={`${testId}-severity`}>Тяжесть: {severityLabel(damage)}</span>
        {bbox && (
          <span data-testid={`${testId}-bbox`}>
            Рамка (CV): [{bbox.map((n) => Math.round(n)).join(", ")}]
          </span>
        )}
        {!bbox && (
          <span data-testid={`${testId}-bbox`}>Координаты рамки отсутствуют</span>
        )}
        {damage.mask_present && <span>Маска: есть</span>}
      </div>

      <div className="flex flex-wrap items-center gap-1">
        {cvSources.length > 0 && (
          <Badge variant="secondary" className="text-[10px]">
            CV
          </Badge>
        )}
        {llmSources.length > 0 && (
          <Badge variant="secondary" className="text-[10px]">
            Vision LLM
          </Badge>
        )}
        {isDemoCached && (
          <Badge variant="secondary" className="text-[10px]">
            Демо-кэш
          </Badge>
        )}
        {isUserAdded && (
          <Badge variant="secondary" className="text-[10px]">
            Пользователь
          </Badge>
        )}
        {reasonCodes.slice(0, 4).map((code) => (
          <span
            key={code}
            className="text-[10px] px-1.5 py-0.5 rounded bg-muted text-muted-foreground"
          >
            {code}
          </span>
        ))}
      </div>

      {overrideEntries.length > 0 && (
        <div className="text-xs text-muted-foreground" data-testid={`${testId}-overrides`}>
          {overrideEntries.map(([key, value]) => (
            <div key={key}>
              Исходное значение ({humanizeRaw(key.replace(/^original_/, ""))}):{" "}
              {String(value ?? "—")}
            </div>
          ))}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t">
        <RepairCostNote compact />
        {damage.needs_user_confirmation && !damage.user_status && (
          <Badge variant="outline" className="text-[10px]">
            Требует подтверждения
          </Badge>
        )}
      </div>

      {canReview && (
        <div className="pt-1 space-y-2">
          <div className="flex flex-wrap gap-1.5">
            <Button
              type="button"
              size="sm"
              variant="secondary"
              disabled={reviewBusy}
              onClick={() =>
                void onReview({
                  action: "confirm",
                  photo_id: photoId,
                  damage_id: damage.damage_id,
                })
              }
              data-testid={`${testId}-confirm`}
            >
              <CheckCircle2 className="h-3.5 w-3.5 mr-1" />
              Подтвердить
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={reviewBusy}
              onClick={() =>
                void onReview({
                  action: "reject",
                  photo_id: photoId,
                  damage_id: damage.damage_id,
                })
              }
              data-testid={`${testId}-reject`}
            >
              <XCircle className="h-3.5 w-3.5 mr-1" />
              Отклонить
            </Button>
            <Button
              type="button"
              size="sm"
              variant="ghost"
              disabled={reviewBusy}
              onClick={() => setEditing((v) => !v)}
              data-testid={`${testId}-edit-toggle`}
            >
              Исправить
            </Button>
          </div>
          {editing && (
            <div className="rounded-md border p-2 space-y-2" data-testid={`${testId}-edit-form`}>
              <div className="grid gap-2 sm:grid-cols-3">
                <div className="space-y-1">
                  <Label htmlFor={`${testId}-type-select`} className="text-xs">
                    Тип повреждения
                  </Label>
                  <select
                    id={`${testId}-type-select`}
                    className="h-8 w-full rounded-md border bg-background px-2 text-xs"
                    value={editType}
                    onChange={(e) => setEditType(e.target.value)}
                    data-testid={`${testId}-edit-type`}
                  >
                    {Array.from(
                      new Set([...Object.keys(DAMAGE_TYPE_LABELS), editType])
                    ).map((type) => (
                      <option key={type} value={type}>
                        {damageTypeLabel(type)}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="space-y-1">
                  <Label htmlFor={`${testId}-part-input`} className="text-xs">
                    Деталь кузова
                  </Label>
                  <Input
                    id={`${testId}-part-input`}
                    className="h-8 text-xs"
                    value={editPart}
                    onChange={(e) => setEditPart(e.target.value)}
                    data-testid={`${testId}-edit-part`}
                  />
                </div>
                <div className="space-y-1">
                  <Label htmlFor={`${testId}-side-select`} className="text-xs">
                    Сторона
                  </Label>
                  <select
                    id={`${testId}-side-select`}
                    className="h-8 w-full rounded-md border bg-background px-2 text-xs"
                    value={editSide}
                    onChange={(e) => setEditSide(e.target.value)}
                    data-testid={`${testId}-edit-side`}
                  >
                    <option value="unspecified">Не указана</option>
                    <option value="left">Слева</option>
                    <option value="right">Справа</option>
                  </select>
                </div>
              </div>
              <div className="flex gap-2">
                <Button
                  type="button"
                  size="sm"
                  disabled={reviewBusy}
                  onClick={() => void saveEdits()}
                  data-testid={`${testId}-edit-save`}
                >
                  Сохранить исправление
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={() => setEditing(false)}
                >
                  Отмена
                </Button>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

interface AddDamageFormProps {
  photoId: string;
  reviewBusy: boolean;
  onReview: (action: ReviewActionPayload) => Promise<boolean>;
}

function AddDamageForm({ photoId, reviewBusy, onReview }: AddDamageFormProps) {
  const [type, setType] = useState("dent");
  const [part, setPart] = useState("");
  const [side, setSide] = useState("unspecified");

  const submit = async () => {
    const normalizedPart = part.trim().toLowerCase().replace(/\s+/g, "_");
    if (!normalizedPart) return;
    const ok = await onReview({
      action: "add_damage",
      photo_id: photoId,
      new_damage: {
        damage_type: type,
        vehicle_part: normalizedPart,
        side,
      },
    });
    if (ok) {
      setPart("");
      setType("dent");
      setSide("unspecified");
    }
  };

  return (
    <div className="rounded-md border p-3 space-y-2" data-testid="hybrid-add-damage-form">
      <div className="grid gap-2 sm:grid-cols-3">
        <div className="space-y-1">
          <Label htmlFor={`add-type-${photoId}`} className="text-xs">
            Тип повреждения
          </Label>
          <select
            id={`add-type-${photoId}`}
            className="h-8 w-full rounded-md border bg-background px-2 text-xs"
            value={type}
            onChange={(e) => setType(e.target.value)}
            data-testid="hybrid-add-type"
          >
            {Object.entries(DAMAGE_TYPE_LABELS)
              .filter(([key]) => key !== "unknown")
              .map(([key, label]) => (
                <option key={key} value={key}>
                  {label}
                </option>
              ))}
          </select>
        </div>
        <div className="space-y-1">
          <Label htmlFor={`add-part-${photoId}`} className="text-xs">
            Деталь кузова
          </Label>
          <Input
            id={`add-part-${photoId}`}
            className="h-8 text-xs"
            placeholder="например, front_fender"
            value={part}
            onChange={(e) => setPart(e.target.value)}
            data-testid="hybrid-add-part"
          />
        </div>
        <div className="space-y-1">
          <Label htmlFor={`add-side-${photoId}`} className="text-xs">
            Сторона
          </Label>
          <select
            id={`add-side-${photoId}`}
            className="h-8 w-full rounded-md border bg-background px-2 text-xs"
            value={side}
            onChange={(e) => setSide(e.target.value)}
            data-testid="hybrid-add-side"
          >
            <option value="unspecified">Не указана</option>
            <option value="left">Слева</option>
            <option value="right">Справа</option>
          </select>
        </div>
      </div>
      <div className="text-xs text-muted-foreground">
        Добавленное вручную повреждение не является экспертной разметкой и не
        используется для обучения модели.
      </div>
      <Button
        type="button"
        size="sm"
        disabled={reviewBusy || !part.trim()}
        onClick={() => void submit()}
        data-testid="hybrid-add-submit"
      >
        <Plus className="h-3.5 w-3.5 mr-1" />
        Добавить повреждение
      </Button>
    </div>
  );
}

interface PhotoBlockProps {
  photo: HybridPhoto;
  photoIndex: number;
  photoPreview?: string;
  canReview: boolean;
  reviewBusy: boolean;
  onReview: (action: ReviewActionPayload) => Promise<boolean>;
}

function PhotoBlock({
  photo,
  photoIndex,
  photoPreview,
  canReview,
  reviewBusy,
  onReview,
}: PhotoBlockProps) {
  const [addOpen, setAddOpen] = useState(false);
  const buckets: Array<{ key: BucketKey; title: string }> = [
    { key: "primary_findings", title: "Основные повреждения" },
    { key: "additional_candidates", title: "Дополнительные кандидаты" },
    { key: "conflicts", title: "Конфликты (требуют решения)" },
  ];
  const rejected = photo.rejected_candidates || [];
  const quality = photo.photo_quality;

  return (
    <div
      className="rounded-lg border p-3 space-y-3"
      data-testid={`hybrid-photo-${photoIndex}`}
      data-status={photo.processing_status}
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          {photoPreview && (
            <img
              src={photoPreview}
              alt={`Фото ${photoIndex + 1}`}
              className="h-12 w-12 rounded object-cover border"
            />
          )}
          <div>
            <p className="font-medium text-sm">Фото {photoIndex + 1}</p>
            <p className="text-[11px] text-muted-foreground font-mono">{photo.photo_id}</p>
          </div>
        </div>
        <StatusBadge status={photo.processing_status} />
      </div>

      {quality && (
        <div className="text-xs text-muted-foreground flex flex-wrap gap-x-4 gap-y-1">
          <span>
            {quality.format.toUpperCase()} · {quality.width}×{quality.height} ·{" "}
            {quality.bytes} байт
          </span>
          {!quality.quality_gate_ok && (
            <span className="text-orange-700 dark:text-orange-400" data-testid={`hybrid-photo-${photoIndex}-quality-warning`}>
              Качество недостаточно: {quality.warnings.join(", ") || "нужно новое фото"}
            </span>
          )}
        </div>
      )}

      <div className="flex flex-wrap gap-1.5">
        {photo.needs_additional_photos && (
          <Badge variant="outline" data-testid={`hybrid-photo-${photoIndex}-needs-photos`}>
            Нужны дополнительные фото
          </Badge>
        )}
        {photo.needs_user_confirmation && (
          <Badge variant="outline" data-testid={`hybrid-photo-${photoIndex}-needs-confirmation`}>
            Требуется подтверждение
          </Badge>
        )}
        {photo.processing_errors.length > 0 && (
          <Badge variant="destructive" data-testid={`hybrid-photo-${photoIndex}-errors`}>
            Ошибки: {photo.processing_errors.join(", ")}
          </Badge>
        )}
      </div>

      {buckets.map(({ key, title }) => {
        const items = photo[key] || [];
        if (items.length === 0 && key !== "primary_findings") return null;
        return (
          <div key={key} className="space-y-2" data-testid={`hybrid-${key}-${photoIndex}`}>
            <h4 className="text-sm font-semibold">
              {title} <span className="text-muted-foreground font-normal">({items.length})</span>
            </h4>
            {items.length === 0 ? (
              <p className="text-xs text-muted-foreground">Повреждения не найдены.</p>
            ) : (
              <div className="space-y-2">
                {items.map((damage, itemIndex) => (
                  <HybridDamageCard
                    key={damage.damage_id}
                    damage={damage}
                    bucket={key}
                    photoId={photo.photo_id}
                    photoIndex={photoIndex}
                    itemIndex={itemIndex}
                    canReview={canReview}
                    reviewBusy={reviewBusy}
                    onReview={onReview}
                  />
                ))}
              </div>
            )}
          </div>
        );
      })}

      {rejected.length > 0 && (
        <details className="rounded-md border p-2" data-testid={`hybrid-rejected-${photoIndex}`}>
          <summary className="text-xs font-medium cursor-pointer text-muted-foreground">
            Отклонённые кандидаты ({rejected.length})
          </summary>
          <div className="space-y-2 mt-2">
            {rejected.map((damage, itemIndex) => (
              <HybridDamageCard
                key={damage.damage_id}
                damage={damage}
                bucket="rejected_candidates"
                photoId={photo.photo_id}
                photoIndex={photoIndex}
                itemIndex={itemIndex}
                canReview={false}
                reviewBusy={reviewBusy}
                onReview={onReview}
              />
            ))}
          </div>
        </details>
      )}

      {canReview && (
        <div className="pt-1 border-t space-y-2">
          <div className="flex flex-wrap gap-2">
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={reviewBusy}
              onClick={() => void onReview({ action: "request_new_photo", photo_id: photo.photo_id })}
              data-testid={`hybrid-request-photo-${photoIndex}`}
            >
              <Camera className="h-3.5 w-3.5 mr-1" />
              Запросить другое фото
            </Button>
            <Button
              type="button"
              size="sm"
              variant="outline"
              disabled={reviewBusy}
              onClick={() => setAddOpen((v) => !v)}
              data-testid={`hybrid-add-damage-toggle-${photoIndex}`}
            >
              <Plus className="h-3.5 w-3.5 mr-1" />
              Добавить пропущенное повреждение
            </Button>
          </div>
          {addOpen && (
            <AddDamageForm photoId={photo.photo_id} reviewBusy={reviewBusy} onReview={onReview} />
          )}
        </div>
      )}
    </div>
  );
}

/* -------------------------------------------------------------------------- */
/* Main panel                                                                 */
/* -------------------------------------------------------------------------- */

interface SelectedFile {
  file: File;
  url: string;
}

export function HybridAssessmentPanel() {
  const [status, setStatus] = useState<HybridStatus | null>(null);
  const [files, setFiles] = useState<SelectedFile[]>([]);
  const filesRef = useRef<SelectedFile[]>([]);
  const [mode, setMode] = useState<string>("");
  const [consent, setConsent] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [assessment, setAssessment] = useState<HybridAssessment | null>(null);
  const [ownerToken, setOwnerToken] = useState<string | null>(null);
  const [reviewBusy, setReviewBusy] = useState(false);
  const [reviewError, setReviewError] = useState<string | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const loadStatus = useCallback(async () => {
    try {
      const response = await fetch("/api/hybrid/status", { cache: "no-store" });
      const data = (await response.json()) as HybridStatus;
      setStatus(data);
      if (data?.enabled && Array.isArray(data.allowed_modes) && data.allowed_modes.length > 0) {
        setMode((current) => {
          if (current && data.allowed_modes.includes(current)) return current;
          return data.allowed_modes.includes("demo") ? "demo" : data.allowed_modes[0];
        });
      }
    } catch {
      setStatus({ enabled: false, allowed_modes: [], external_ai_enabled: false });
    }
  }, []);

  useEffect(() => {
    void loadStatus();
  }, [loadStatus]);

  useEffect(() => {
    filesRef.current = files;
  }, [files]);

  useEffect(() => {
    return () => {
      filesRef.current.forEach((item) => URL.revokeObjectURL(item.url));
    };
  }, []);

  const addFiles = (incoming: FileList | null) => {
    if (!incoming || incoming.length === 0) return;
    const next: SelectedFile[] = [];
    for (const file of Array.from(incoming)) {
      if (files.length + next.length >= 10) break;
      next.push({ file, url: URL.createObjectURL(file) });
    }
    if (next.length > 0) {
      setFiles((prev) => [...prev, ...next]);
      setError(null);
    }
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const removeFile = (index: number) => {
    setFiles((prev) => {
      const target = prev[index];
      if (target) URL.revokeObjectURL(target.url);
      return prev.filter((_, i) => i !== index);
    });
  };

  const clearAll = () => {
    setFiles((prev) => {
      prev.forEach((item) => URL.revokeObjectURL(item.url));
      return [];
    });
    setAssessment(null);
    setOwnerToken(null);
    setError(null);
    setReviewError(null);
    setConsent(false);
    if (fileInputRef.current) fileInputRef.current.value = "";
  };

  const submitAssessment = async () => {
    if (files.length === 0 || !mode) return;
    setSubmitting(true);
    setError(null);
    setReviewError(null);
    setAssessment(null);
    setOwnerToken(null);
    try {
      const form = new FormData();
      files.forEach(({ file }) => {
        form.append("photos", file, file.name);
      });
      form.append("mode", mode);
      form.append("consent_external_ai", mode === "hybrid" && consent ? "true" : "false");
      const response = await fetch("/api/hybrid/assessment", {
        method: "POST",
        body: form,
      });
      const data = await readJson(response);
      if (!response.ok) {
        setError(describeError(response.status, data.detail));
        return;
      }
      const token = typeof data.owner_token === "string" ? data.owner_token : null;
      const { owner_token: _ignored, ...rest } = data as Record<string, unknown> & {
        owner_token?: string;
      };
      setOwnerToken(token);
      setAssessment(rest as unknown as HybridAssessment);
    } catch {
      setError("Не удалось связаться с сервером. Проверьте подключение и попробуйте ещё раз.");
    } finally {
      setSubmitting(false);
    }
  };

  const sendReview = useCallback(
    async (action: ReviewActionPayload): Promise<boolean> => {
      if (!assessment || !ownerToken) return false;
      setReviewBusy(true);
      setReviewError(null);
      try {
        const response = await fetch(
          `/api/hybrid/assessment/${encodeURIComponent(assessment.assessment_id)}/review`,
          {
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "X-Assessment-Token": ownerToken,
            },
            body: JSON.stringify(action),
          },
        );
        const data = await readJson(response);
        if (!response.ok) {
          setReviewError(describeError(response.status, data.detail));
          return false;
        }
        const finalAssessment = data.final_assessment as HybridAssessment | undefined;
        if (finalAssessment) {
          setAssessment(finalAssessment);
        }
        return true;
      } catch {
        setReviewError("Не удалось сохранить исправление. Попробуйте ещё раз.");
        return false;
      } finally {
        setReviewBusy(false);
      }
    },
    [assessment, ownerToken],
  );

  const photoIds = useMemo(() => {
    const map = new Map<string, string>();
    if (assessment) {
      assessment.photos.forEach((photo, index) => {
        const selected = files[index];
        if (selected) map.set(photo.photo_id, selected.url);
      });
    }
    return map;
  }, [assessment, files]);

  if (!status) return null;

  // Default (flag off): the experimental panel is not rendered at all; the
  // existing production interface stays untouched.
  if (!status.enabled) return null;

  if (status.backend_available === false) {
    return (
      <Card className="overflow-visible border-dashed" data-testid="hybrid-panel">
        <CardHeader className="pb-3">
          <CardTitle className="text-base flex items-center gap-2">
            <FlaskConical className="h-4 w-4" />
            Экспериментальная гибридная оценка
            <Badge variant="outline" className="text-[10px]">
              P1.0 · эксперимент
            </Badge>
          </CardTitle>
        </CardHeader>
        <CardContent className="space-y-3">
          <p className="text-sm text-orange-700 dark:text-orange-400" data-testid="hybrid-backend-unavailable">
            Python-бэкенд экспериментальной оценки недоступен. Запустите локальный сервис
            (uvicorn) или проверьте адрес AVTOBOT_PYTHON_URL.
          </p>
          <Button type="button" size="sm" variant="outline" onClick={() => void loadStatus()}>
            <RefreshCw className="h-3.5 w-3.5 mr-1" />
            Проверить снова
          </Button>
        </CardContent>
      </Card>
    );
  }

  const allowedModes = status.allowed_modes || [];
  const needsConsent = mode === "hybrid";
  const canReview = Boolean(assessment && ownerToken);
  const showDemoNotice = Boolean(assessment?.demo);

  return (
    <Card className="overflow-visible border-dashed" data-testid="hybrid-panel">
      <CardHeader className="pb-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <CardTitle className="text-base flex items-center gap-2">
            <FlaskConical className="h-4 w-4" />
            Экспериментальная гибридная оценка
            <Badge variant="outline" className="text-[10px]">
              P1.0 · эксперимент
            </Badge>
          </CardTitle>
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => void loadStatus()}
            data-testid="hybrid-refresh-status"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </Button>
        </div>
        <p className="text-xs text-muted-foreground">
          Локальное компьютерное зрение + независимый Vision LLM + проверка свидетельств.
          Статусы уверенности — эвристические, не калиброванная вероятность.
        </p>
      </CardHeader>
      <CardContent className="space-y-4">
        <div className="grid gap-3 sm:grid-cols-2">
          <div className="space-y-1">
            <Label htmlFor="hybrid-mode-select" className="text-xs">
              Режим анализа
            </Label>
            <select
              id="hybrid-mode-select"
              className="h-9 w-full rounded-md border bg-background px-2 text-sm"
              value={mode}
              onChange={(e) => {
                setMode(e.target.value);
                setError(null);
              }}
              disabled={submitting}
              data-testid="hybrid-mode-select"
            >
              {allowedModes.map((value) => (
                <option key={value} value={value}>
                  {MODE_LABELS[value] || value}
                </option>
              ))}
            </select>
            {mode === "demo" && (
              <p className="text-[11px] text-muted-foreground">
                Демо использует только заранее сохранённые локальные результаты по совпадению
                SHA256 фото. Новые запросы к AI не выполняются.
              </p>
            )}
            {mode === "cv_only" && (
              <p className="text-[11px] text-muted-foreground">
                Только локальный CV-анализ, без обращения к Vision LLM.
              </p>
            )}
            {needsConsent && (
              <p className="text-[11px] text-muted-foreground">
                {status.external_ai_enabled
                  ? "Внешний AI включён на сервере."
                  : "Внешний AI отключён на сервере: без него режим вернёт частичный результат (только CV)."}
              </p>
            )}
          </div>

          <div className="space-y-1">
            <Label htmlFor="hybrid-file-input" className="text-xs">
              Фотографии (JPEG / PNG / WEBP, до 10 шт.)
            </Label>
            <div className="flex flex-wrap gap-2">
              <input
                ref={fileInputRef}
                id="hybrid-file-input"
                type="file"
                accept="image/jpeg,image/png,image/webp"
                multiple
                className="hidden"
                onChange={(e) => addFiles(e.target.files)}
                disabled={submitting}
                data-testid="hybrid-file-input"
              />
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => fileInputRef.current?.click()}
                disabled={submitting}
                data-testid="hybrid-choose-files"
              >
                <ImagePlus className="h-3.5 w-3.5 mr-1" />
                Выбрать фото
              </Button>
              {files.length > 0 && (
                <Button
                  type="button"
                  size="sm"
                  variant="ghost"
                  onClick={clearAll}
                  disabled={submitting}
                  data-testid="hybrid-clear-files"
                >
                  <Trash2 className="h-3.5 w-3.5 mr-1" />
                  Очистить
                </Button>
              )}
            </div>
            <p className="text-[11px] text-muted-foreground">
              Выбрано файлов: <span data-testid="hybrid-file-count">{files.length}</span>
            </p>
          </div>
        </div>

        {files.length > 0 && (
          <div className="flex flex-wrap gap-2" data-testid="hybrid-file-previews">
            {files.map((item, index) => (
              <div key={`${item.file.name}-${index}`} className="relative">
                <img
                  src={item.url}
                  alt={item.file.name}
                  className="h-16 w-16 rounded border object-cover"
                />
                <button
                  type="button"
                  aria-label={`Убрать ${item.file.name}`}
                  className="absolute -top-1.5 -right-1.5 h-5 w-5 rounded-full bg-background border text-xs flex items-center justify-center"
                  onClick={() => removeFile(index)}
                  disabled={submitting}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}

        {needsConsent && (
          <label className="flex items-start gap-2 text-xs cursor-pointer" htmlFor="hybrid-consent">
            <input
              id="hybrid-consent"
              type="checkbox"
              className="mt-0.5"
              checked={consent}
              onChange={(e) => setConsent(e.target.checked)}
              disabled={submitting}
              data-testid="hybrid-consent"
            />
            <span>
              Я согласен на отправку фото во внешний AI-сервис (Vision LLM) для независимого
              анализа. Без согласия внешний AI не вызывается.
            </span>
          </label>
        )}

        <div className="flex flex-wrap items-center gap-3">
          <Button
            type="button"
            onClick={() => void submitAssessment()}
            disabled={submitting || files.length === 0 || !mode}
            data-testid="hybrid-submit"
          >
            {submitting ? (
              <Loader2 className="h-4 w-4 mr-2 animate-spin" />
            ) : (
              <FlaskConical className="h-4 w-4 mr-2" />
            )}
            {submitting ? "Анализ выполняется…" : "Анализировать (экспериментально)"}
          </Button>
          {submitting && (
            <span className="text-xs text-muted-foreground" data-testid="hybrid-analyzing">
              Состояние: анализ выполняется…
            </span>
          )}
        </div>

        {error && (
          <div
            className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive"
            role="alert"
            data-testid="hybrid-error"
          >
            {error}
          </div>
        )}

        {assessment && (
          <div className="space-y-4" data-testid="hybrid-result">
            {showDemoNotice && (
              <div
                className="rounded-md border border-blue-300 bg-blue-50 dark:bg-blue-950/30 dark:border-blue-800 p-3 text-xs text-blue-900 dark:text-blue-200 space-y-1"
                data-testid="hybrid-demo-banner"
              >
                <p className="font-medium">
                  Демонстрационный режим: использованы заранее сохранённые данные (кэш по
                  SHA256), свежий AI-анализ не выполнялся.
                </p>
                {assessment.source_availability?.demo_source && (
                  <p className="font-mono text-[11px]">
                    Источник: {assessment.source_availability.demo_source}
                  </p>
                )}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2">
              <StatusBadge status={assessment.processing_status} />
              {assessment.needs_user_confirmation && (
                <Badge variant="outline" data-testid="hybrid-needs-confirmation">
                  Требуется подтверждение пользователем
                </Badge>
              )}
              {assessment.needs_additional_photos && (
                <Badge variant="outline" data-testid="hybrid-needs-photos">
                  Нужны дополнительные фото
                </Badge>
              )}
              {assessment.user_review && (
                <Badge variant="secondary" data-testid="hybrid-reviewed-badge">
                  Оценка проверена пользователем
                </Badge>
              )}
            </div>

            <div
              className="rounded-md border p-3 flex flex-wrap items-center justify-between gap-2 bg-muted/40"
              data-testid="hybrid-cost-block"
            >
              <div className="space-y-1">
                <p className="text-sm font-medium">{REPAIR_COST_NOTE}</p>
                <p className="text-[11px] text-muted-foreground">
                  Экспериментальный расчёт (P1.2) доступен только при включённом feature flag; по умолчанию не считается.
                </p>
                {assessment?.pricing_prep?.repair_cost_estimate ? (
                  <div className="text-xs space-y-1" data-testid="hybrid-cost-estimate">
                    <p>Статус оценки: {String((assessment.pricing_prep.repair_cost_estimate as any).estimate_status || "unknown")}</p>
                    <p className="text-muted-foreground">Это предварительная оценка, не финальная смета. Отсутствующие цены не показываются как 0 ₽.</p>
                  </div>
                ) : (
                  <p className="text-[11px] text-muted-foreground">Если движок выключен или данных недостаточно, итог не показывается как 0 ₽.</p>
                )}
              </div>
            </div>

            <div className="rounded-md border p-3 space-y-1 text-xs" data-testid="hybrid-sources">
              <div className="flex flex-wrap gap-2">
                <Badge variant={assessment.source_availability?.cv_available ? "secondary" : "outline"}>
                  CV: {assessment.source_availability?.cv_available ? "доступен" : "недоступен"}
                </Badge>
                <Badge variant={assessment.source_availability?.llm_available ? "secondary" : "outline"}>
                  Vision LLM:{" "}
                  {assessment.source_availability?.llm_available ? "доступен" : "недоступен"}
                </Badge>
              </div>
              {assessment.source_availability?.cv_error && (
                <p className="text-muted-foreground">
                  CV: {assessment.source_availability.cv_error}
                </p>
              )}
              {assessment.source_availability?.llm_error && (
                <p className="text-muted-foreground">
                  LLM: {assessment.source_availability.llm_error}
                </p>
              )}
              {assessment.processing_errors.length > 0 && (
                <div className="space-y-1" data-testid="hybrid-processing-errors">
                  <p className="font-medium flex items-center gap-1">
                    <AlertTriangle className="h-3 w-3" />
                    Ошибки обработки
                  </p>
                  <div className="flex flex-wrap gap-1">
                    {assessment.processing_errors.map((code) => (
                      <span key={code} className="px-1.5 py-0.5 rounded bg-muted font-mono text-[11px]">
                        {code}
                      </span>
                    ))}
                  </div>
                </div>
              )}
              <p className="text-[11px] text-muted-foreground">
                Контракт: {assessment.contract_version} · Оценка: {assessment.assessment_id}
              </p>
            </div>

            {reviewError && (
              <div
                className="rounded-md border border-destructive/40 bg-destructive/10 p-3 text-sm text-destructive"
                role="alert"
                data-testid="hybrid-review-error"
              >
                {reviewError}
              </div>
            )}

            {assessment.user_review && (
              <p className="text-[11px] text-muted-foreground" data-testid="hybrid-original-preserved-note">
                Исходный AI-результат сохранён отдельно и не изменяется. Правки пользователя не
                являются экспертной разметкой и не используются для обучения модели.
              </p>
            )}

            <div className="space-y-3">
              {assessment.photos.map((photo, photoIndex) => (
                <PhotoBlock
                  key={photo.photo_id}
                  photo={photo}
                  photoIndex={photoIndex}
                  photoPreview={photoIds.get(photo.photo_id)}
                  canReview={canReview}
                  reviewBusy={reviewBusy}
                  onReview={sendReview}
                />
              ))}
            </div>

            {assessment.cross_photo_links.length > 0 && (
              <div
                className="rounded-md border p-3 space-y-2"
                data-testid="hybrid-cross-photo-links"
              >
                <h4 className="text-sm font-semibold flex items-center gap-2">
                  <Link2 className="h-4 w-4" />
                  Возможные совпадения между фото
                </h4>
                <p className="text-[11px] text-muted-foreground">
                  Автоматическое объединение и суммирование повреждений не выполняется — решение
                  принимает пользователь.
                </p>
                {assessment.cross_photo_links.map((link, linkIndex) => (
                  <div
                    key={link.link_id}
                    className="rounded-md border p-2 space-y-1 text-xs"
                    data-testid={`hybrid-link-${linkIndex}`}
                  >
                    <p className="font-medium">
                      {link.photo_id_a} ↔ {link.photo_id_b}: возможный дубликат
                    </p>
                    <p className="text-muted-foreground">
                      {link.basis
                        .map((item) => LINK_BASIS_LABELS[item] || humanizeRaw(item))
                        .join("; ")}
                    </p>
                    {link.user_decision ? (
                      <Badge variant="secondary" data-testid={`hybrid-link-${linkIndex}-decision`}>
                        Решение пользователя:{" "}
                        {link.user_decision === "merge" ? "объединить" : "разделить"}
                      </Badge>
                    ) : (
                      <Badge variant="outline">Решение не принято</Badge>
                    )}
                    {canReview && (
                      <div className="flex flex-wrap gap-2 pt-1">
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          disabled={reviewBusy}
                          onClick={() =>
                            void sendReview({
                              action: "resolve_cross_photo_link",
                              photo_id: link.photo_id_a,
                              link_id: link.link_id,
                              new_value: "merge",
                            })
                          }
                          data-testid={`hybrid-link-${linkIndex}-merge`}
                        >
                          Объединить (возможный дубликат)
                        </Button>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          disabled={reviewBusy}
                          onClick={() =>
                            void sendReview({
                              action: "resolve_cross_photo_link",
                              photo_id: link.photo_id_a,
                              link_id: link.link_id,
                              new_value: "split",
                            })
                          }
                          data-testid={`hybrid-link-${linkIndex}-split`}
                        >
                          Разделить (разные повреждения)
                        </Button>
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
              <Info className="h-3 w-3" />
              <span>
                Координаты рамок показываются только при наличии CV-свидетельства; для
                LLM-кандидатов без CV координаты не выдумываются.
              </span>
            </div>
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted-foreground">
              <ShieldAlert className="h-3 w-3" />
              <span>
                {assessment.demo
                  ? "Демо-результат нельзя считать свежим AI-анализом."
                  : "Повреждения и статусы требуют проверки пользователем."}
              </span>
            </div>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
