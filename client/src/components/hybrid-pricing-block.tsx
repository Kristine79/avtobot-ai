import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  Loader2,
  Plus,
  RefreshCw,
  Trash2,
} from "lucide-react";

/* -------------------------------------------------------------------------- */
/* Types (pricing API response, P1.2/P1.2.2)                                  */
/* -------------------------------------------------------------------------- */

interface Money {
  amount: string;
  currency?: string;
}

interface Bounds {
  low?: Money | null;
  base?: Money | null;
  high?: Money | null;
}

interface ComponentSummary extends Bounds {
  priced_operations_count?: number;
  unpriced_operations_count?: number;
  has_data?: boolean;
}

interface CostBreakdown {
  labor?: ComponentSummary | null;
  parts?: ComponentSummary | null;
  materials?: ComponentSummary | null;
}

interface PricedSource {
  source?: string | null;
  source_url?: string | null;
  observed_at?: string | null;
  freshness?: string | null;
  legal_status?: string | null;
  record_id?: string | null;
  manual_price_id?: string | null;
  user_provided?: boolean;
  verified?: boolean | null;
  comment?: string | null;
  materials_included?: unknown;
  bundled?: unknown;
}

interface PricingLine {
  damage_id?: string | null;
  canonical_part?: string | null;
  vehicle_part?: string | null;
  operation?: string | null;
  operation_name?: string | null;
  operation_kind?: string | null;
  cost_kind?: string | null;
  quantity?: string | null;
  status?: string | null;
  priced?: (Bounds & {
    price_type?: string;
    bound_type?: string;
    reason_codes?: string[];
    source?: PricedSource | null;
    warnings?: string[];
  }) | null;
  missing_reason?: string | null;
}

interface MissingItem {
  damage_id?: string | null;
  canonical_part?: string | null;
  vehicle_part?: string | null;
  operation?: string | null;
  operation_name?: string | null;
  cost_kind?: string | null;
  reason?: string | null;
}

interface PricingScenario {
  scenario: string;
  estimate_status: string;
  bound_type?: string;
  known_subtotal?: Bounds | null;
  final_total?: null;
  final_total_note?: string;
  coverage?: {
    required_operations_count?: number;
    priced_operations_count?: number;
    unpriced_operations_count?: number;
    diagnostic_required_count?: number;
  };
  cost_breakdown?: CostBreakdown | null;
  missing_items?: MissingItem[];
  lines?: PricingLine[];
  sources?: string[];
  source_details?: PricedSource[];
  manual_prices_used?: string[];
  warnings?: string[];
}

interface ConfirmedDamage {
  damage_id?: string | null;
  vehicle_part?: string;
  damage_type?: string;
  side?: string;
  confidence_status?: string | null;
  user_status?: string | null;
  applicable_scenarios?: string[];
  selected_scenario?: string | null;
  requested_scenario?: string | null;
  selection_inapplicable?: boolean;
}

interface PricingEstimate {
  engine_version?: string;
  deterministic?: boolean;
  currency?: string;
  region?: string | null;
  assessment_id?: string | null;
  estimate_status?: string;
  confirmed_damages?: ConfirmedDamage[];
  repair_vs_replace?: PricingScenario[];
  scenario_selections?: Record<string, string>;
  inapplicable_selections?: Array<{
    damage_id?: string;
    requested_scenario?: string;
    reason?: string;
  }>;
  manual_prices_used?: string[];
  excluded_manual_prices?: ExcludedManualPrice[];
  limitations?: string[];
}

interface ManualPrice {
  manual_price_id: string;
  damage_id?: string | null;
  operation?: string | null;
  canonical_part?: string | null;
  category?: string;
  price?: number;
  price_min?: number;
  price_max?: number | null;
  price_type?: string;
  currency?: string;
  source?: string;
  comment?: string | null;
  observed_at?: string | null;
  region?: string | null;
  verified?: boolean;
  user_provided?: boolean;
}

interface ExcludedManualPrice extends ManualPrice {
  reason?: string;
  included?: boolean;
}

interface PricingResponse {
  assessment_id?: string;
  enabled?: boolean;
  repair_cost?: null;
  note?: string;
  revision?: number;
  scenario_selections?: Record<string, string>;
  estimate?: PricingEstimate | null;
  manual_prices?: ManualPrice[];
}

interface LineOption {
  key: string;
  damage_id?: string | null;
  operation: string;
  canonical_part?: string | null;
  vehicle_part?: string | null;
  operation_name?: string | null;
  cost_kind?: string | null;
}

type ManualCategory = "part" | "labor" | "material";
type ManualPriceType = "FIXED_PRICE" | "FROM_PRICE" | "RANGE_PRICE";

interface ManualFormState {
  mode: "create" | "edit";
  manual_price_id?: string;
  category: ManualCategory;
  line: LineOption;
  amount: string;
  price_type: ManualPriceType;
  price_max: string;
  comment: string;
  observed_at?: string | null;
}

/* -------------------------------------------------------------------------- */
/* Labels and formatting                                                      */
/* -------------------------------------------------------------------------- */

const MANUAL_PRICE_WARNING =
  "Цена указана пользователем. Независимая проверка не проводилась.";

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
  trunk_or_tailgate: "Крышка багажника/дверь багажника",
  mirror: "Зеркало",
  wheel: "Колесо",
  roof: "Крыша",
  fender: "Крыло",
  quarter_panel: "Заднее крыло/четверть",
  sill: "Порог",
  body_shell: "Кузов (геометрия)",
  unknown: "Не определено",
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

const SIDE_LABELS: Record<string, string> = {
  left: "Слева",
  right: "Справа",
  unspecified: "Сторона не указана",
};

const OPERATION_LABELS: Record<string, string> = {
  surface_repair: "Ремонт поверхности",
  dent_repair: "Рихтовка/ремонт вмятины",
  plastic_repair: "Ремонт пластика",
  replace_part: "Замена детали",
  remove_install: "Снятие/установка",
  paint_element: "Окраска элемента",
  local_painting: "Локальная окраска",
  polish: "Полировка",
  pdr: "Беспокрасочное удаление вмятин (PDR)",
  structural_repair: "Силовой/структурный ремонт",
  diagnostic_required: "Требуется диагностика",
  materials: "Материалы",
  consumables: "Расходники",
};

const ESTIMATE_STATUS_LABELS: Record<string, string> = {
  UNAVAILABLE: "Недостаточно данных для расчёта",
  DIAGNOSTIC_REQUIRED: "Необходим дополнительный осмотр",
  PARTIAL_ESTIMATE: "Предварительная оценка (неполная)",
  COMPLETE_REFERENCE_ESTIMATE: "Справочная оценка по всем позициям",
};

const ESTIMATE_STATUS_CLASSES: Record<string, string> = {
  UNAVAILABLE: "bg-muted text-foreground",
  DIAGNOSTIC_REQUIRED: "bg-orange-100 text-orange-800 dark:bg-orange-900/30 dark:text-orange-400",
  PARTIAL_ESTIMATE: "bg-yellow-100 text-yellow-800 dark:bg-yellow-900/30 dark:text-yellow-400",
  COMPLETE_REFERENCE_ESTIMATE: "bg-green-100 text-green-800 dark:bg-green-900/30 dark:text-green-400",
};

const SCENARIO_LABELS: Record<string, string> = {
  REPAIR: "Ремонт",
  REPLACE: "Замена",
  DIAGNOSTICS: "Диагностика",
};

const SCENARIO_OPTION_LABELS: Record<string, string> = {
  repair: "Ремонт",
  replace: "Замена",
  diagnostics: "Диагностика",
};

const EXCLUDED_REASON_LABELS: Record<string, string> = {
  damage_id_required: "Цена не привязана к повреждению и не применена.",
  damage_not_in_current_estimate:
    "Повреждение удалено или отклонено — цена сохранена в истории, но не участвует в расчёте.",
  part_changed_or_mismatch:
    "Деталь повреждения изменена — цена относится к другой детали и не применена.",
  operation_not_applicable_after_change:
    "Операция больше не подходит к текущему типу повреждения — цена сохранена, но не применена.",
  excluded_by_scenario_selection:
    "Операция не входит в выбранный вариант по этому повреждению — цена не применена.",
  shadowed_by_earlier_manual_price:
    "Для этой операции уже применена другая ручная цена.",
};

const CATEGORY_LABELS: Record<ManualCategory, string> = {
  part: "Деталь",
  labor: "Работа",
  material: "Материал",
};

const PRICE_TYPE_LABELS: Record<ManualPriceType, string> = {
  FIXED_PRICE: "Фиксированная цена",
  FROM_PRICE: "Цена от",
  RANGE_PRICE: "Диапазон цен",
};

function humanizeRaw(value: string): string {
  return value.replace(/_/g, " ");
}

function partLabel(part?: string | null): string {
  if (!part) return "Не определено";
  return PART_LABELS[part] || humanizeRaw(part);
}

function damageTypeLabel(value?: string | null): string {
  if (!value) return "Не определено";
  return DAMAGE_TYPE_LABELS[value] || humanizeRaw(value);
}

function sideLabel(value?: string | null): string {
  if (!value) return SIDE_LABELS.unspecified;
  return SIDE_LABELS[value] || humanizeRaw(value);
}

function operationLabel(operation?: string | null, explicitName?: string | null): string {
  if (explicitName && explicitName.trim()) return explicitName.trim();
  if (!operation) return "Операция не указана";
  return OPERATION_LABELS[operation] || humanizeRaw(operation);
}

function estimateStatusLabel(status?: string): string {
  if (!status) return "Статус не определён";
  return ESTIMATE_STATUS_LABELS[status] || humanizeRaw(status);
}

function excludedReasonLabel(reason?: string): string {
  if (!reason) return "Причина исключения не указана.";
  return EXCLUDED_REASON_LABELS[reason] || humanizeRaw(reason);
}

function parseAmount(value: string | undefined | null): number | null {
  if (value === undefined || value === null || value === "") return null;
  const amount = Number(String(value).replace(",", ".").trim());
  if (!Number.isFinite(amount)) return null;
  return amount;
}

function formatMoneyNumber(value: number): string {
  const hasFraction = Math.abs(value - Math.round(value)) > 0.004;
  return `${value.toLocaleString("ru-RU", {
    minimumFractionDigits: hasFraction ? 2 : 0,
    maximumFractionDigits: 2,
  })} ₽`;
}

function moneyAmount(money?: Money | null): number | null {
  if (!money || typeof money.amount !== "string") return null;
  const amount = Number(money.amount);
  return Number.isFinite(amount) ? amount : null;
}

/**
 * Render known price bounds honestly: FROM_PRICE as "от X ₽", range without
 * a guessed midpoint, and missing data as "Нет данных" (never 0 ₽).
 */
function formatBounds(bounds?: Bounds | null): string {
  if (!bounds) return "Нет данных";
  const low = moneyAmount(bounds.low);
  const base = moneyAmount(bounds.base);
  const high = moneyAmount(bounds.high);
  if (low === null && base === null && high === null) return "Нет данных";
  if (low !== null && high !== null && low <= high + 0.005) {
    if (Math.abs(low - high) < 0.005) return formatMoneyNumber(low);
    return `${formatMoneyNumber(low)} – ${formatMoneyNumber(high)}`;
  }
  if (low !== null) return `от ${formatMoneyNumber(low)}`;
  if (base !== null) return formatMoneyNumber(base);
  if (high !== null) return `до ${formatMoneyNumber(high)}`;
  return "Нет данных";
}

function formatManualAmount(manual: ManualPrice): string {
  const raw = manual.price ?? manual.price_min;
  const amount = typeof raw === "number" ? raw : Number(raw);
  if (!Number.isFinite(amount) || amount <= 0) return "Цена не указана";
  if (manual.price_type === "FROM_PRICE") return `от ${formatMoneyNumber(amount)}`;
  if (
    manual.price_type === "RANGE_PRICE" &&
    typeof manual.price_max === "number" &&
    Number.isFinite(manual.price_max) &&
    manual.price_max >= amount
  ) {
    return `${formatMoneyNumber(amount)} – ${formatMoneyNumber(manual.price_max)}`;
  }
  return formatMoneyNumber(amount);
}

function componentText(summary?: ComponentSummary | null): string {
  if (!summary) return "Нет данных";
  const text = formatBounds(summary);
  if (text !== "Нет данных") return text;
  if ((summary.unpriced_operations_count || 0) > 0) return "Нет цены";
  return "Нет данных";
}

function safeHttpUrl(value?: string | null): string | null {
  if (!value || typeof value !== "string") return null;
  return /^https?:\/\//i.test(value) ? value : null;
}

function describePricingError(status: number, detail: unknown): string {
  const code =
    typeof detail === "string" && /^[A-Za-z0-9_.:-]+$/.test(detail) ? detail : "";
  if (status === 503) return "Экспериментальный расчёт стоимости отключён на сервере.";
  if (status === 403) return "Нет доступа к оценке: проверьте токен оценки.";
  if (status === 404) return "Оценка не найдена.";
  if (status === 429) return "Слишком много запросов. Повторите позже.";
  if (status === 422) {
    if (code.startsWith("invalid_manual_price")) {
      return "Проверьте цену: она должна быть больше 0 и не более 100 000 000 ₽, а поля — корректными.";
    }
    if (code === "manual_price_not_found") return "Ручная цена не найдена.";
    if (code === "invalid_scenario_selection") return "Некорректный выбор варианта ремонта.";
    return "Некорректные данные запроса.";
  }
  if (status === 502) return "Python-бэкенд недоступен. Запустите локальный сервис.";
  if (status === 500) return "Внутренняя ошибка расчёта стоимости.";
  if (code) return `Ошибка запроса (${code}).`;
  return `Ошибка запроса (${status}).`;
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

function optionKey(option: Pick<LineOption, "damage_id" | "canonical_part" | "operation">): string {
  return `${option.damage_id || ""}|${option.canonical_part || ""}|${option.operation || ""}`;
}

function lineToOption(line: PricingLine): LineOption | null {
  if (!line.operation) return null;
  const option: LineOption = {
    key: "",
    damage_id: line.damage_id ?? null,
    operation: line.operation,
    canonical_part: line.canonical_part ?? null,
    vehicle_part: line.vehicle_part ?? null,
    operation_name: line.operation_name ?? null,
    cost_kind: line.cost_kind ?? null,
  };
  option.key = optionKey(option);
  return option;
}

function optionLabel(option: LineOption): string {
  const part = partLabel(option.canonical_part || option.vehicle_part);
  return `${part} — ${operationLabel(option.operation, option.operation_name)}`;
}

function optionsForCategory(allOptions: LineOption[], category: ManualCategory): LineOption[] {
  if (category === "part") {
    return allOptions.filter(
      (option) => option.cost_kind === "part" || option.operation === "replace_part",
    );
  }
  if (category === "material") {
    return allOptions.filter(
      (option) =>
        option.cost_kind === "material" ||
        option.operation === "materials" ||
        option.operation === "consumables",
    );
  }
  return allOptions.filter((option) => {
    if (option.operation === "diagnostic_required") return false;
    if (option.cost_kind) return option.cost_kind === "labor";
    return option.operation !== "replace_part" && option.operation !== "materials" && option.operation !== "consumables";
  });
}

function normalizeManualPriceType(value?: string): ManualPriceType {
  if (value === "FROM_PRICE" || value === "RANGE_PRICE") return value;
  return "FIXED_PRICE";
}

function normalizeManualCategory(value?: string): ManualCategory {
  if (value === "labor" || value === "material") return value;
  return "part";
}

/* -------------------------------------------------------------------------- */
/* Main pricing block                                                         */
/* -------------------------------------------------------------------------- */

export interface HybridPricingBlockProps {
  assessmentId: string;
  ownerToken: string | null;
  refreshKey?: number;
}

export function HybridPricingBlock({
  assessmentId,
  ownerToken,
  refreshKey = 0,
}: HybridPricingBlockProps) {
  const [pricing, setPricing] = useState<PricingResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [form, setForm] = useState<ManualFormState | null>(null);
  const [manualBusy, setManualBusy] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [manualError, setManualError] = useState<string | null>(null);
  const [manualMessage, setManualMessage] = useState<string | null>(null);
  const [selectionBusy, setSelectionBusy] = useState<string | null>(null);
  const [selectionError, setSelectionError] = useState<string | null>(null);
  const requestIdRef = useRef(0);
  const lastRevisionRef = useRef(-1);

  useEffect(() => {
    lastRevisionRef.current = -1;
  }, [assessmentId, ownerToken]);

  const loadPricing = useCallback(async (): Promise<boolean> => {
    if (!assessmentId || !ownerToken) return false;
    const requestId = ++requestIdRef.current;
    try {
      const response = await fetch(
        `/api/hybrid/assessment/${encodeURIComponent(assessmentId)}/pricing`,
        {
          method: "GET",
          cache: "no-store",
          headers: { "X-Assessment-Token": ownerToken },
        },
      );
      const data = await readJson(response);
      if (requestId !== requestIdRef.current) return false;
      if (!response.ok) {
        setPricing(null);
        setLoadError(describePricingError(response.status, data.detail));
        return false;
      }
      const responseRevision = typeof data.revision === "number" ? data.revision : null;
      if (responseRevision !== null && responseRevision < lastRevisionRef.current) {
        // A delayed response from an older revision must never replace newer
        // state; hide the estimate rather than show stale numbers as current.
        setPricing(null);
        setLoadError("Данные расчёта устарели. Обновите расчёт стоимости.");
        return false;
      }
      if (responseRevision !== null) {
        lastRevisionRef.current = Math.max(lastRevisionRef.current, responseRevision);
      }
      setPricing(data as unknown as PricingResponse);
      setLoadError(null);
      return true;
    } catch {
      if (requestId !== requestIdRef.current) return false;
      setPricing(null);
      setLoadError("Не удалось получить расчёт стоимости. Проверьте подключение к серверу.");
      return false;
    }
  }, [assessmentId, ownerToken]);

  const reloadPricing = useCallback(async (): Promise<boolean> => {
    if (!assessmentId || !ownerToken) return false;
    setLoading(true);
    let requestId = requestIdRef.current;
    try {
      const promise = loadPricing();
      requestId = requestIdRef.current;
      return await promise;
    } finally {
      if (requestIdRef.current === requestId) setLoading(false);
    }
  }, [assessmentId, ownerToken, loadPricing]);

  useEffect(() => {
    setPricing(null);
    setLoadError(null);
    setForm(null);
    setManualError(null);
    setManualMessage(null);
    setSelectionError(null);
    setManualBusy(false);
    setDeletingId(null);
    setSelectionBusy(null);
    if (!assessmentId || !ownerToken) {
      setLoading(false);
      return;
    }
    const requestId = requestIdRef.current + 1;
    setLoading(true);
    void loadPricing().finally(() => {
      if (requestIdRef.current === requestId) setLoading(false);
    });
    return () => {
      requestIdRef.current += 1;
    };
  }, [assessmentId, ownerToken, refreshKey, loadPricing]);

  const refreshPricing = async () => {
    if (!assessmentId || !ownerToken) return;
    await reloadPricing();
  };

  const selectScenario = async (damageId: string, scenario: string | null) => {
    if (!ownerToken || selectionBusy) return;
    setSelectionBusy(damageId);
    setSelectionError(null);
    setManualMessage(null);
    try {
      const response = await fetch(
        `/api/hybrid/assessment/${encodeURIComponent(assessmentId)}/scenario-selection`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Assessment-Token": ownerToken,
          },
          body: JSON.stringify({ damage_id: damageId, scenario }),
        },
      );
      const data = await readJson(response);
      if (!response.ok) {
        setSelectionError(describePricingError(response.status, data.detail));
        return;
      }
      if (typeof data.revision === "number") {
        lastRevisionRef.current = Math.max(lastRevisionRef.current, data.revision);
      }
      await reloadPricing();
    } catch {
      setSelectionError(
        "Не удалось сохранить выбор варианта. Проверьте подключение и попробуйте ещё раз.",
      );
    } finally {
      setSelectionBusy(null);
    }
  };

  const estimate = pricing?.enabled ? pricing.estimate ?? null : null;
  const enabled = pricing?.enabled === true;
  const manualPrices = useMemo(() => pricing?.manual_prices || [], [pricing]);
  const excludedManualPrices = useMemo(
    () => estimate?.excluded_manual_prices || [],
    [estimate],
  );
  const excludedManualById = useMemo(() => {
    const map = new Map<string, ExcludedManualPrice>();
    for (const item of excludedManualPrices) {
      if (item.manual_price_id) map.set(item.manual_price_id, item);
    }
    return map;
  }, [excludedManualPrices]);
  const usedManualIds = useMemo(
    () => new Set(estimate?.manual_prices_used || []),
    [estimate],
  );

  const scenarios = useMemo(() => estimate?.repair_vs_replace || [], [estimate]);
  const allLineOptions = useMemo(() => {
    const map = new Map<string, LineOption>();
    for (const scenario of scenarios) {
      for (const line of scenario.lines || []) {
        const option = lineToOption(line);
        if (option && !map.has(option.key)) map.set(option.key, option);
      }
    }
    return Array.from(map.values());
  }, [scenarios]);

  const partOptions = useMemo(() => optionsForCategory(allLineOptions, "part"), [allLineOptions]);
  const laborOptions = useMemo(() => optionsForCategory(allLineOptions, "labor"), [allLineOptions]);

  const formOptions = useMemo(() => {
    if (!form) return [];
    const matching = optionsForCategory(allLineOptions, form.category);
    if (matching.some((option) => optionKey(option) === optionKey(form.line))) return matching;
    return [form.line, ...matching];
  }, [allLineOptions, form]);

  const openCreateForm = (category: "part" | "labor") => {
    const options = category === "part" ? partOptions : laborOptions;
    if (options.length === 0) return;
    setForm({
      mode: "create",
      category,
      line: options[0],
      amount: "",
      price_type: "FIXED_PRICE",
      price_max: "",
      comment: "",
    });
    setManualError(null);
    setManualMessage(null);
  };

  const openEditForm = (manual: ManualPrice) => {
    const category = normalizeManualCategory(manual.category);
    const baseOption: LineOption = {
      key: "",
      damage_id: manual.damage_id ?? null,
      operation: manual.operation || "",
      canonical_part: manual.canonical_part ?? null,
      vehicle_part: manual.canonical_part ?? null,
      operation_name: null,
      cost_kind: category === "part" ? "part" : category === "material" ? "material" : "labor",
    };
    baseOption.key = optionKey(baseOption);
    const matching = optionsForCategory(allLineOptions, category).find(
      (option) => optionKey(option) === baseOption.key,
    );
    const amount = manual.price ?? manual.price_min;
    setForm({
      mode: "edit",
      manual_price_id: manual.manual_price_id,
      category,
      line: matching || baseOption,
      amount: amount !== undefined && amount !== null ? String(amount) : "",
      price_type: normalizeManualPriceType(manual.price_type),
      price_max:
        manual.price_max !== undefined && manual.price_max !== null
          ? String(manual.price_max)
          : "",
      comment: manual.comment || "",
      observed_at: manual.observed_at || null,
    });
    setManualError(null);
    setManualMessage(null);
  };

  const submitManualPrice = async () => {
    if (!form || !ownerToken) return;
    const amount = parseAmount(form.amount);
    if (amount === null || amount <= 0 || amount > 100000000) {
      setManualError("Укажите цену больше 0 и не более 100 000 000 ₽.");
      return;
    }
    let priceMax: number | null = null;
    if (form.price_type === "RANGE_PRICE") {
      priceMax = parseAmount(form.price_max);
      if (priceMax === null || priceMax <= 0 || priceMax > 100000000) {
        setManualError("Укажите верхнюю границу диапазона больше 0 и не более 100 000 000 ₽.");
        return;
      }
      if (priceMax < amount) {
        setManualError("Верхняя граница диапазона не может быть меньше нижней.");
        return;
      }
    }
    setManualBusy(true);
    setManualError(null);
    setManualMessage(null);
    try {
      const payload: Record<string, unknown> = {
        damage_id: form.line.damage_id || "",
        operation: form.line.operation || "",
        canonical_part: form.line.canonical_part || "",
        category: form.category,
        price: amount,
        price_type: form.price_type,
        currency: "RUB",
        source: "user_provided",
        comment: form.comment.trim(),
      };
      if (form.price_type === "RANGE_PRICE" && priceMax !== null) {
        payload.price_max = priceMax;
      }
      if (form.mode === "edit" && form.manual_price_id) {
        payload.manual_price_id = form.manual_price_id;
      }
      if (form.observed_at) payload.observed_at = form.observed_at;
      const response = await fetch(
        `/api/hybrid/assessment/${encodeURIComponent(assessmentId)}/manual-price`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
            "X-Assessment-Token": ownerToken,
          },
          body: JSON.stringify(payload),
        },
      );
      const data = await readJson(response);
      if (!response.ok) {
        setManualError(describePricingError(response.status, data.detail));
        return;
      }
      setForm(null);
      const ok = await reloadPricing();
      if (ok) {
        setManualMessage("Цена сохранена. Расчёт обновлён.");
      }
    } catch {
      setManualError("Не удалось сохранить цену. Проверьте подключение и попробуйте ещё раз.");
    } finally {
      setManualBusy(false);
    }
  };

  const deleteManualPrice = async (manualPriceId: string) => {
    if (!ownerToken) return;
    setManualBusy(true);
    setDeletingId(manualPriceId);
    setManualError(null);
    setManualMessage(null);
    try {
      const response = await fetch(
        `/api/hybrid/assessment/${encodeURIComponent(assessmentId)}/manual-price/${encodeURIComponent(manualPriceId)}`,
        {
          method: "DELETE",
          headers: { "X-Assessment-Token": ownerToken },
        },
      );
      const data = await readJson(response);
      if (!response.ok) {
        setManualError(describePricingError(response.status, data.detail));
        return;
      }
      if (form?.mode === "edit" && form.manual_price_id === manualPriceId) {
        setForm(null);
      }
      const ok = await reloadPricing();
      if (ok) {
        setManualMessage("Цена удалена. Расчёт обновлён.");
      }
    } catch {
      setManualError("Не удалось удалить цену. Проверьте подключение и попробуйте ещё раз.");
    } finally {
      setManualBusy(false);
      setDeletingId(null);
    }
  };

  const busy = loading || manualBusy;
  const topStatus = estimate?.estimate_status || "UNAVAILABLE";
  const scenariosWithLines = scenarios.filter((scenario) => (scenario.lines || []).length > 0);
  const visibleScenarios =
    scenariosWithLines.length > 0
      ? scenariosWithLines
      : scenarios.filter((scenario) => scenario.scenario === "REPAIR");

  return (
    <div
      className="rounded-md border p-3 space-y-3 bg-muted/40"
      data-testid="hybrid-cost-block"
    >
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div className="space-y-1">
          <p className="text-sm font-medium">Предварительная стоимость ремонта</p>
          <p className="text-[11px] text-muted-foreground">
            Экспериментальный справочный расчёт. Это предварительная оценка, не финальная
            смета; отсутствующие цены не показываются как 0 ₽.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          {estimate && (
            <Badge
              className={`${ESTIMATE_STATUS_CLASSES[topStatus] || "bg-muted text-foreground"} no-default-hover-elevate no-default-active-elevate`}
              data-testid="hybrid-pricing-status"
              data-status={topStatus}
            >
              {estimateStatusLabel(topStatus)}
            </Badge>
          )}
          <Button
            type="button"
            size="sm"
            variant="ghost"
            onClick={() => void refreshPricing()}
            disabled={busy || !ownerToken}
            data-testid="hybrid-pricing-refresh"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </Button>
        </div>
      </div>

      {loading && !pricing && (
        <p className="text-xs text-muted-foreground flex items-center gap-1" data-testid="hybrid-pricing-loading">
          <Loader2 className="h-3.5 w-3.5 animate-spin" />
          Расчёт стоимости загружается…
        </p>
      )}
      {loading && pricing && (
        <p className="text-[11px] text-muted-foreground" data-testid="hybrid-pricing-refreshing">
          Обновление расчёта…
        </p>
      )}

      {loadError && (
        <div
          className="rounded-md border border-destructive/40 bg-destructive/10 p-2 text-xs text-destructive"
          role="alert"
          data-testid="hybrid-pricing-error"
        >
          {loadError}
        </div>
      )}

      {!loading && !pricing && !loadError && (
        <p className="text-xs text-muted-foreground">Расчёт стоимости недоступен.</p>
      )}

      {pricing && !enabled && (
        <p className="text-xs text-muted-foreground" data-testid="hybrid-pricing-disabled">
          Расчёт стоимости отключён на сервере (feature flag). Ручные цены недоступны.
        </p>
      )}

      {enabled && !estimate && !loadError && (
        <p className="text-xs text-muted-foreground" data-testid="hybrid-pricing-unavailable">
          Данные расчёта не получены.
        </p>
      )}

      {enabled && estimate && (
        <div className="space-y-3">
          <div className="rounded-md border bg-background/60 p-2 space-y-1" data-testid="hybrid-pricing-damages">
            <p className="text-xs font-medium">Повреждённые детали</p>
            {(estimate.confirmed_damages || []).length === 0 ? (
              <p className="text-xs text-muted-foreground">
                Подтверждённых повреждений нет — расчёт не выполняется.
              </p>
            ) : (
              <ul className="space-y-1.5 text-xs">
                {(estimate.confirmed_damages || []).map((damage, index) => {
                  const did = damage.damage_id || "";
                  const applicable = damage.applicable_scenarios || [];
                  const selected = damage.selected_scenario || null;
                  const staleSelection = Boolean(damage.selection_inapplicable);
                  const rowBusy = selectionBusy !== null || !ownerToken || !did;
                  return (
                    <li
                      key={`${did || "damage"}-${index}`}
                      className="rounded border bg-background/40 p-2 space-y-1"
                      data-testid={`hybrid-pricing-damage-${index}`}
                    >
                      <div className="flex flex-wrap items-center gap-x-2 gap-y-0.5">
                        <span className="font-medium">
                          {partLabel(damage.vehicle_part)}
                        </span>
                        <span className="text-muted-foreground">
                          {damageTypeLabel(damage.damage_type)} · {sideLabel(damage.side)}
                        </span>
                        {did && (
                          <span className="font-mono text-[10px] text-muted-foreground">
                            {did}
                          </span>
                        )}
                      </div>
                      <div
                        className="flex flex-wrap items-center gap-1.5"
                        data-testid={`hybrid-scenario-options-${index}`}
                      >
                        <span className="text-[11px] text-muted-foreground">Вариант:</span>
                        {applicable.length === 0 ? (
                          <span className="text-[11px] text-muted-foreground">
                            нет применимых вариантов
                          </span>
                        ) : (
                          applicable.map((option) => {
                            const isSelected = selected === option;
                            return (
                              <Button
                                key={option}
                                type="button"
                                size="sm"
                                variant={isSelected ? "default" : "outline"}
                                className="h-7 px-2 text-[11px]"
                                disabled={rowBusy || busy}
                                aria-pressed={isSelected}
                                onClick={() => void selectScenario(did, option)}
                                data-testid={`hybrid-scenario-select-${index}-${option}`}
                              >
                                {SCENARIO_OPTION_LABELS[option] || humanizeRaw(option)}
                              </Button>
                            );
                          })
                        )}
                        {(selected || staleSelection) && !rowBusy && (
                          <Button
                            type="button"
                            size="sm"
                            variant="ghost"
                            className="h-7 px-2 text-[11px]"
                            disabled={busy}
                            onClick={() => void selectScenario(did, null)}
                            data-testid={`hybrid-scenario-clear-${index}`}
                          >
                            Сбросить выбор
                          </Button>
                        )}
                        {selectionBusy === did && (
                          <Loader2 className="h-3.5 w-3.5 animate-spin" />
                        )}
                      </div>
                      <p
                        className="text-[11px] text-muted-foreground"
                        data-testid={`hybrid-scenario-hint-${index}`}
                      >
                        {staleSelection
                          ? `Ранее выбранный вариант (${
                              SCENARIO_OPTION_LABELS[damage.requested_scenario || ""] ||
                              humanizeRaw(damage.requested_scenario || "")
                            }) больше не подходит к текущему повреждению и не применён.`
                          : selected
                            ? `Выбран вариант «${
                                SCENARIO_OPTION_LABELS[selected] || humanizeRaw(selected)
                              }» — второй вариант для этой детали не суммируется.`
                            : "Вариант не выбран — ремонт и замена показаны отдельно и не суммируются."}
                      </p>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>

          {selectionError && (
            <div
              className="rounded-md border border-destructive/40 bg-destructive/10 p-2 text-xs text-destructive"
              role="alert"
              data-testid="hybrid-scenario-error"
            >
              {selectionError}
            </div>
          )}

          {visibleScenarios
            .map((scenario) => {
              const scenarioKey = scenario.scenario.toLowerCase();
              const status = scenario.estimate_status || "UNAVAILABLE";
              const breakdown = scenario.cost_breakdown || {};
              const manualUsed =
                (scenario.manual_prices_used || []).length > 0 ||
                (scenario.lines || []).some((line) => line.status === "PRICED_MANUAL") ||
                (scenario.source_details || []).some((source) => source.user_provided);
              const sourceDetails = scenario.source_details || [];
              const fallbackUrls = scenario.sources || [];
              const unpricedCount = scenario.coverage?.unpriced_operations_count || 0;
              return (
                <div
                  key={scenario.scenario}
                  className="rounded-md border bg-background/60 p-2 space-y-2"
                  data-testid={`hybrid-pricing-scenario-${scenarioKey}`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <p className="text-xs font-semibold">
                      Вариант: {SCENARIO_LABELS[scenario.scenario] || humanizeRaw(scenario.scenario)}
                    </p>
                    <Badge
                      variant="outline"
                      className={`${ESTIMATE_STATUS_CLASSES[status] || ""} text-[10px]`}
                      data-testid={`hybrid-pricing-status-${scenarioKey}`}
                    >
                      {estimateStatusLabel(status)}
                    </Badge>
                  </div>

                  <div className="grid gap-2 sm:grid-cols-2 lg:grid-cols-4">
                    <div className="rounded border p-2" data-testid={`hybrid-pricing-labor-${scenarioKey}`}>
                      <p className="text-[11px] text-muted-foreground">Работы</p>
                      <p className="text-sm font-medium">{componentText(breakdown.labor)}</p>
                    </div>
                    <div className="rounded border p-2" data-testid={`hybrid-pricing-parts-${scenarioKey}`}>
                      <p className="text-[11px] text-muted-foreground">Детали</p>
                      <p className="text-sm font-medium">{componentText(breakdown.parts)}</p>
                    </div>
                    <div className="rounded border p-2" data-testid={`hybrid-pricing-materials-${scenarioKey}`}>
                      <p className="text-[11px] text-muted-foreground">Материалы</p>
                      <p className="text-sm font-medium">{componentText(breakdown.materials)}</p>
                    </div>
                    <div className="rounded border p-2" data-testid={`hybrid-pricing-subtotal-${scenarioKey}`}>
                      <p className="text-[11px] text-muted-foreground">Известный промежуточный итог</p>
                      <p className="text-sm font-medium">
                        {formatBounds(scenario.known_subtotal)}
                      </p>
                    </div>
                  </div>

                  {(unpricedCount > 0 || status !== "COMPLETE_REFERENCE_ESTIMATE") && (
                    <p className="text-[11px] text-muted-foreground">
                      {status === "DIAGNOSTIC_REQUIRED"
                        ? "Требуется дополнительный осмотр: часть операций нельзя оценить по текущим данным."
                        : unpricedCount > 0
                          ? `Не оценено позиций: ${unpricedCount}. Итог не является полной сметой.`
                          : "Оценка справочная и не является финальной сметой."}
                    </p>
                  )}

                  {(scenario.missing_items || []).length > 0 && (
                    <div
                      className="rounded border border-orange-300/60 bg-orange-50/60 dark:bg-orange-950/20 p-2 space-y-1"
                      data-testid={`hybrid-pricing-missing-${scenarioKey}`}
                    >
                      <p className="text-[11px] font-medium flex items-center gap-1">
                        <AlertTriangle className="h-3 w-3" />
                        Нет данных о цене
                      </p>
                      <ul className="space-y-0.5 text-[11px]">
                        {(scenario.missing_items || []).map((item, index) => (
                          <li key={`${item.damage_id || "m"}-${item.operation || "op"}-${index}`}>
                            {partLabel(item.canonical_part || item.vehicle_part)} —{" "}
                            {operationLabel(item.operation, item.operation_name)}
                            {item.reason ? (
                              <span className="text-muted-foreground">
                                {" "}
                                ({item.reason === "no_matching_price_reference"
                                  ? "нет подходящей справочной цены"
                                  : humanizeRaw(item.reason)})
                              </span>
                            ) : null}
                          </li>
                        ))}
                      </ul>
                    </div>
                  )}

                  {(scenario.lines || []).length > 0 && (
                    <div className="space-y-1.5" data-testid={`hybrid-pricing-lines-${scenarioKey}`}>
                      <p className="text-[11px] font-medium">Операции и цены</p>
                      {(scenario.lines || []).map((line, index) => {
                        const isMissing = line.status === "MISSING_PRICE" || !line.priced;
                        const isManual = line.status === "PRICED_MANUAL";
                        return (
                          <div
                            key={`${line.damage_id || "l"}-${line.operation || "op"}-${index}`}
                            className="rounded border p-2 text-xs space-y-1"
                            data-testid={`hybrid-pricing-line-${scenarioKey}-${index}`}
                          >
                            <div className="flex flex-wrap items-start justify-between gap-2">
                              <div>
                                <p className="font-medium">
                                  {operationLabel(line.operation, line.operation_name)}
                                </p>
                                <p className="text-muted-foreground">
                                  {partLabel(line.canonical_part || line.vehicle_part)}
                                  {line.quantity && line.quantity !== "1"
                                    ? ` · количество: ${line.quantity}`
                                    : ""}
                                </p>
                              </div>
                              <div className="text-right">
                                {isMissing ? (
                                  <Badge variant="outline" className="text-[10px]">
                                    Нет цены
                                  </Badge>
                                ) : (
                                  <>
                                    {isManual && (
                                      <Badge variant="outline" className="text-[10px] mr-1">
                                        Цена пользователя
                                      </Badge>
                                    )}
                                    <span className="font-medium">{formatBounds(line.priced)}</span>
                                  </>
                                )}
                              </div>
                            </div>
                            {isManual && (
                              <p className="text-[11px] text-orange-700 dark:text-orange-400">
                                {MANUAL_PRICE_WARNING}
                              </p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}

                  {manualUsed && (
                    <p
                      className="rounded border border-orange-300/60 bg-orange-50/60 dark:bg-orange-950/20 p-2 text-[11px] text-orange-800 dark:text-orange-300"
                      data-testid={`hybrid-pricing-manual-warning-${scenarioKey}`}
                    >
                      {MANUAL_PRICE_WARNING}
                    </p>
                  )}

                  {(sourceDetails.length > 0 || fallbackUrls.length > 0) && (
                    <div className="space-y-1" data-testid={`hybrid-pricing-sources-${scenarioKey}`}>
                      <p className="text-[11px] font-medium">Источники и даты</p>
                      {sourceDetails.length > 0 ? (
                        sourceDetails.map((source, index) => {
                          const url = safeHttpUrl(source.source_url);
                          return (
                            <div
                              key={`${source.record_id || source.manual_price_id || source.source || "src"}-${index}`}
                              className="text-[11px] text-muted-foreground space-y-0.5"
                            >
                              <p>
                                {source.source ||
                                  source.record_id ||
                                  (source.user_provided ? "Цена пользователя" : "Источник")}
                                {" · "}
                                Дата: {source.observed_at || "не указана"}
                              </p>
                              {url && (
                                <a
                                  href={url}
                                  target="_blank"
                                  rel="noreferrer noopener"
                                  className="underline break-all"
                                >
                                  {url}
                                </a>
                              )}
                              {source.user_provided && (
                                <p className="text-orange-700 dark:text-orange-400">
                                  {MANUAL_PRICE_WARNING}
                                </p>
                              )}
                            </div>
                          );
                        })
                      ) : (
                        fallbackUrls.map((url) => {
                          const safeUrl = safeHttpUrl(url);
                          return (
                            <p key={url} className="text-[11px] text-muted-foreground">
                              {safeUrl ? (
                                <a
                                  href={safeUrl}
                                  target="_blank"
                                  rel="noreferrer noopener"
                                  className="underline break-all"
                                >
                                  {safeUrl}
                                </a>
                              ) : (
                                url
                              )}{" "}
                              · Дата: не указана
                            </p>
                          );
                        })
                      )}
                    </div>
                  )}
                </div>
              );
            })}

          <p
            className="text-[11px] text-muted-foreground"
            data-testid="hybrid-pricing-scenarios-note"
          >
            Ремонт, замена и диагностика — альтернативные варианты: они никогда не суммируются
            между собой. Для каждой детали можно выбрать один применимый вариант.
          </p>

          <div
            className="rounded-md border bg-background/60 p-2 space-y-2"
            data-testid="hybrid-pricing-manual"
          >
            <div className="space-y-1">
              <p className="text-xs font-semibold">Ручные цены</p>
              <p className="text-[11px] text-muted-foreground">
                Ручные цены хранятся только в этой оценке и не изменяют исходные AI-данные.
                После добавления, изменения или удаления расчёт обновляется.
              </p>
            </div>

            {manualPrices.length > 0 && (
              <p
                className="rounded border border-orange-300/60 bg-orange-50/60 dark:bg-orange-950/20 p-2 text-[11px] text-orange-800 dark:text-orange-300"
                data-testid="hybrid-pricing-manual-warning"
              >
                {MANUAL_PRICE_WARNING}
              </p>
            )}

            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => openCreateForm("part")}
                disabled={busy || !ownerToken || partOptions.length === 0}
                data-testid="hybrid-pricing-add-part"
              >
                <Plus className="h-3.5 w-3.5 mr-1" />
                Добавить цену детали
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => openCreateForm("labor")}
                disabled={busy || !ownerToken || laborOptions.length === 0}
                data-testid="hybrid-pricing-add-labor"
              >
                <Plus className="h-3.5 w-3.5 mr-1" />
                Добавить цену работы
              </Button>
            </div>

            {partOptions.length === 0 && (
              <p className="text-[11px] text-muted-foreground">
                В текущем расчёте нет операции замены детали — ручную цену детали добавить
                некуда.
              </p>
            )}
            {laborOptions.length === 0 && (
              <p className="text-[11px] text-muted-foreground">
                В текущем расчёте нет операций для ручной оценки работы.
              </p>
            )}

            {form && (
              <form
                className="rounded-md border p-2 space-y-2"
                onSubmit={(event) => {
                  event.preventDefault();
                  void submitManualPrice();
                }}
                data-testid="hybrid-manual-price-form"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-xs font-medium">
                    {form.mode === "edit" ? "Изменить ручную цену" : `Добавить цену: ${CATEGORY_LABELS[form.category]}`}
                  </p>
                  <Badge variant="outline" className="text-[10px]">
                    {CATEGORY_LABELS[form.category]}
                  </Badge>
                </div>

                <div className="grid gap-2 sm:grid-cols-2">
                  <div className="space-y-1 sm:col-span-2">
                    <Label htmlFor="hybrid-manual-price-line" className="text-[11px]">
                      Позиция расчёта
                    </Label>
                    <select
                      id="hybrid-manual-price-line"
                      className="h-9 w-full rounded-md border bg-background px-2 text-xs"
                      value={optionKey(form.line)}
                      onChange={(event) => {
                        const next = formOptions.find(
                          (option) => optionKey(option) === event.target.value,
                        );
                        if (next) setForm({ ...form, line: next });
                      }}
                      disabled={manualBusy}
                      data-testid="hybrid-manual-price-line"
                    >
                      {formOptions.map((option) => (
                        <option key={optionKey(option)} value={optionKey(option)}>
                          {optionLabel(option)}
                        </option>
                      ))}
                    </select>
                  </div>

                  <div className="space-y-1">
                    <Label htmlFor="hybrid-manual-price-amount" className="text-[11px]">
                      Цена, ₽
                    </Label>
                    <Input
                      id="hybrid-manual-price-amount"
                      type="number"
                      min="0.01"
                      max="100000000"
                      step="0.01"
                      inputMode="decimal"
                      value={form.amount}
                      onChange={(event) => setForm({ ...form, amount: event.target.value })}
                      disabled={manualBusy}
                      data-testid="hybrid-manual-price-amount"
                    />
                  </div>

                  <div className="space-y-1">
                    <Label htmlFor="hybrid-manual-price-type" className="text-[11px]">
                      Тип цены
                    </Label>
                    <select
                      id="hybrid-manual-price-type"
                      className="h-9 w-full rounded-md border bg-background px-2 text-xs"
                      value={form.price_type}
                      onChange={(event) =>
                        setForm({
                          ...form,
                          price_type: normalizeManualPriceType(event.target.value),
                        })
                      }
                      disabled={manualBusy}
                      data-testid="hybrid-manual-price-type"
                    >
                      {(Object.keys(PRICE_TYPE_LABELS) as ManualPriceType[]).map((value) => (
                        <option key={value} value={value}>
                          {PRICE_TYPE_LABELS[value]}
                        </option>
                      ))}
                    </select>
                  </div>

                  {form.price_type === "RANGE_PRICE" && (
                    <div className="space-y-1">
                      <Label htmlFor="hybrid-manual-price-max" className="text-[11px]">
                        Верхняя граница, ₽
                      </Label>
                      <Input
                        id="hybrid-manual-price-max"
                        type="number"
                        min="0.01"
                        max="100000000"
                        step="0.01"
                        inputMode="decimal"
                        value={form.price_max}
                        onChange={(event) => setForm({ ...form, price_max: event.target.value })}
                        disabled={manualBusy}
                        data-testid="hybrid-manual-price-max"
                      />
                    </div>
                  )}

                  <div className={`space-y-1 ${form.price_type === "RANGE_PRICE" ? "" : "sm:col-span-2"}`}>
                    <Label htmlFor="hybrid-manual-price-comment" className="text-[11px]">
                      Комментарий (необязательно)
                    </Label>
                    <Input
                      id="hybrid-manual-price-comment"
                      type="text"
                      maxLength={300}
                      value={form.comment}
                      onChange={(event) => setForm({ ...form, comment: event.target.value })}
                      disabled={manualBusy}
                      data-testid="hybrid-manual-price-comment"
                    />
                  </div>
                </div>

                <div className="flex flex-wrap gap-2">
                  <Button
                    type="submit"
                    size="sm"
                    disabled={manualBusy}
                    data-testid="hybrid-manual-price-save"
                  >
                    {manualBusy ? (
                      <Loader2 className="h-3.5 w-3.5 mr-1 animate-spin" />
                    ) : (
                      <CheckCircle2 className="h-3.5 w-3.5 mr-1" />
                    )}
                    {form.mode === "edit" ? "Сохранить изменения" : "Сохранить цену"}
                  </Button>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    onClick={() => setForm(null)}
                    disabled={manualBusy}
                    data-testid="hybrid-manual-price-cancel"
                  >
                    Отмена
                  </Button>
                </div>
              </form>
            )}

            {manualError && (
              <div
                className="rounded-md border border-destructive/40 bg-destructive/10 p-2 text-xs text-destructive"
                role="alert"
                data-testid="hybrid-manual-price-error"
              >
                {manualError}
              </div>
            )}

            {manualMessage && (
              <div
                className="rounded-md border border-green-300/60 bg-green-50/60 dark:bg-green-950/20 p-2 text-xs text-green-800 dark:text-green-300"
                data-testid="hybrid-manual-price-message"
              >
                {manualMessage}
              </div>
            )}

            {manualPrices.length === 0 ? (
              <p className="text-xs text-muted-foreground" data-testid="hybrid-manual-price-empty">
                Ручные цены не добавлены.
              </p>
            ) : (
              <div className="space-y-1.5" data-testid="hybrid-manual-price-list">
                {manualPrices.map((manual) => {
                  const category = normalizeManualCategory(manual.category);
                  const lineLabel = `${partLabel(manual.canonical_part)} — ${operationLabel(
                    manual.operation,
                  )}`;
                  const excluded = excludedManualById.get(manual.manual_price_id);
                  const isUsed = usedManualIds.has(manual.manual_price_id);
                  return (
                    <div
                      key={manual.manual_price_id}
                      className="rounded border p-2 text-xs flex flex-wrap items-start justify-between gap-2"
                      data-testid={`hybrid-manual-price-item-${manual.manual_price_id}`}
                    >
                      <div className="space-y-0.5">
                        <div className="flex flex-wrap items-center gap-1.5">
                          <p className="font-medium">
                            {CATEGORY_LABELS[category]} · {formatManualAmount(manual)}
                          </p>
                          {excluded ? (
                            <Badge
                              variant="outline"
                              className="text-[10px]"
                              data-testid={`hybrid-manual-price-excluded-badge-${manual.manual_price_id}`}
                            >
                              Не применена
                            </Badge>
                          ) : isUsed ? (
                            <Badge
                              variant="secondary"
                              className="text-[10px]"
                              data-testid={`hybrid-manual-price-used-badge-${manual.manual_price_id}`}
                            >
                              Применена в расчёте
                            </Badge>
                          ) : null}
                        </div>
                        <p className="text-muted-foreground">{lineLabel}</p>
                        <p className="text-[11px] text-muted-foreground">
                          Источник: {manual.source || "user_provided"} · Дата:{" "}
                          {manual.observed_at || "не указана"}
                        </p>
                        {excluded && (
                          <p
                            className="text-[11px] text-orange-700 dark:text-orange-400"
                            data-testid={`hybrid-manual-price-excluded-${manual.manual_price_id}`}
                          >
                            {excludedReasonLabel(excluded.reason)} Цена сохранена в истории.
                          </p>
                        )}
                        {manual.comment && (
                          <p className="text-[11px] text-muted-foreground">
                            Комментарий: {manual.comment}
                          </p>
                        )}
                      </div>
                      <div className="flex flex-wrap gap-1.5">
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          onClick={() => openEditForm(manual)}
                          disabled={manualBusy}
                          data-testid={`hybrid-manual-price-edit-${manual.manual_price_id}`}
                        >
                          Изменить
                        </Button>
                        <Button
                          type="button"
                          size="sm"
                          variant="outline"
                          onClick={() => void deleteManualPrice(manual.manual_price_id)}
                          disabled={manualBusy}
                          data-testid={`hybrid-manual-price-delete-${manual.manual_price_id}`}
                        >
                          {deletingId === manual.manual_price_id ? (
                            <Loader2 className="h-3.5 w-3.5 mr-1 animate-spin" />
                          ) : (
                            <Trash2 className="h-3.5 w-3.5 mr-1" />
                          )}
                          Удалить
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}

            <p className="text-[11px] text-muted-foreground flex items-start gap-1">
              <Info className="h-3 w-3 mt-0.5 shrink-0" />
              Справочные цены носят ознакомительный характер. Ручные цены не проверены
              независимо и не заменяют осмотр автомобиля.
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
