import OpenAI from "openai";
import type { AssessmentResult, DamageItem, SeverityLevel, DecisionOutcome, DamageType } from "@shared/schema";

const openai = new OpenAI({
  apiKey: process.env.OPENAI_API_KEY,
  baseURL: process.env.OPENAI_BASE_URL,
});

const DAMAGE_ANALYSIS_PROMPT = `You are an expert vehicle damage assessor AI for the Russian market. Analyze the provided image of a vehicle and identify all visible damage.

Use these REAL RUSSIAN MARKET PRICES for repair cost estimates (based on 2024-2025 AUTOSTAT data, prices increased ~30% YoY):

BODY REPAIR (кузовной ремонт):
- Small dent (PDR/вмятина до 5см): 3,000-8,000₽
- Medium dent (вмятина 5-15см): 8,000-20,000₽
- Large dent with paint (вмятина с покраской): 15,000-40,000₽
- Deep scratch (глубокая царапина): 5,000-15,000₽
- Surface scratch (поверхностная царапина): 2,000-5,000₽
- Paint touch-up (локальная покраска): 8,000-25,000₽
- Full panel repaint (полная покраска панели): 25,000-50,000₽
- Bumper repair (ремонт бампера): 10,000-30,000₽
- Bumper replacement (замена бампера): 25,000-80,000₽
- Door repair (ремонт двери): 15,000-45,000₽
- Door replacement (замена двери): 40,000-120,000₽
- Hood repair (ремонт капота): 20,000-50,000₽
- Fender repair (ремонт крыла): 15,000-40,000₽

GLASS & LIGHTS (стёкла и оптика):
- Windshield replacement (замена лобового стекла): 15,000-60,000₽
- Side window (боковое стекло): 8,000-25,000₽
- Headlight repair (ремонт фары): 5,000-15,000₽
- Headlight replacement (замена фары): 15,000-80,000₽ (original), 8,000-25,000₽ (aftermarket)
- Tail light replacement (замена заднего фонаря): 10,000-40,000₽
- Mirror replacement (замена зеркала): 8,000-35,000₽

STRUCTURAL (структурные повреждения):
- Frame straightening (рихтовка рамы): 50,000-200,000₽
- Structural damage repair: 100,000-500,000₽+
- Suspension damage: 30,000-150,000₽

RUST TREATMENT (обработка ржавчины):
- Small rust spot: 5,000-15,000₽
- Medium rust area: 15,000-40,000₽
- Extensive rust repair: 40,000-100,000₽+

For each piece of damage you detect, provide:
1. Type of damage (one of: dent, scratch, crack, broken_light, broken_mirror, broken_window, paint_damage, rust, bumper_damage, structural_damage)
2. Severity (minor, moderate, or severe)
3. Location on the vehicle (e.g., "передний бампер", "водительская дверь", "заднее левое крыло")
4. Detailed description of the damage in Russian
5. Estimated repair cost in Russian Rubles (₽) - use the price ranges above
6. Your confidence level (0-100%)

Also provide:
- Overall severity assessment (minor, moderate, or severe)
- A decision recommendation:
  - "auto_approve" - for minor damage under 180,000₽ total that is clearly documented
  - "human_review" - for moderate damage between 180,000₽-630,000₽ or unclear damage
  - "escalate" - for severe damage over 630,000₽ or potential structural/safety issues
- Reason for the decision (in Russian)
- Repair recommendations (in Russian)
- Vehicle information if identifiable (make, model, year, color)

If no damage is visible, return an empty damages array and set decision to "auto_approve" with appropriate messaging.

Respond in JSON format matching this structure:
{
  "damages": [
    {
      "type": "dent",
      "severity": "minor",
      "location": "передний бампер",
      "description": "Небольшая вмятина диаметром около 5 см",
      "estimatedCost": 8000,
      "confidence": 85
    }
  ],
  "totalEstimatedCost": 8000,
  "overallSeverity": "minor",
  "decision": "auto_approve",
  "decisionReason": "Незначительное повреждение с чёткой документацией и низкой стоимостью ремонта",
  "repairRecommendations": ["Рекомендуется PDR (беспокрасочное удаление вмятин)", "Нет проблем с безопасностью"],
  "vehicleInfo": {
    "make": "Toyota",
    "model": "Camry",
    "year": "2022",
    "color": "серебристый"
  }
}`;

// Analyze multiple images for comprehensive damage assessment
export async function analyzeMultipleImages(imagesBase64: string[]): Promise<AssessmentResult> {
  try {
    // Build content array with all images
    const imageContent: any[] = [
      {
        type: "text",
        text: `Пожалуйста, проанализируйте эти ${imagesBase64.length} изображений автомобиля на предмет повреждений. Объедините все обнаруженные повреждения со всех фото в единую оценку. Используйте цены в российских рублях.`,
      },
      ...imagesBase64.map((img, idx) => ({
        type: "image_url",
        image_url: {
          url: img,
          detail: "high"
        },
      })),
    ];

    const response = await openai.chat.completions.create({
      model: "gpt-4o",
      messages: [
        {
          role: "system",
          content: DAMAGE_ANALYSIS_PROMPT + `

ВАЖНО: Вы анализируете несколько фотографий одного автомобиля. Объедините все обнаруженные повреждения в единый список, избегая дублирования. Если одно и то же повреждение видно на нескольких фото, учитывайте его только один раз.`,
        },
        {
          role: "user",
          content: imageContent,
        },
      ],
      max_completion_tokens: 4096,
      response_format: { type: "json_object" },
    });

    const content = response.choices[0]?.message?.content;
    if (!content) {
      throw new Error("No response from AI model");
    }

    const result = JSON.parse(content);
    
    // Validate and sanitize the response
    const validDamageTypes = ["dent", "scratch", "crack", "broken_light", "broken_mirror", "broken_window", "paint_damage", "rust", "bumper_damage", "structural_damage"];
    const validSeverities = ["minor", "moderate", "severe"];
    const validDecisions = ["auto_approve", "human_review", "escalate"];

    const damages: DamageItem[] = (result.damages || []).map((d: any) => ({
      type: validDamageTypes.includes(d.type) ? d.type : "scratch",
      severity: validSeverities.includes(d.severity) ? d.severity : "moderate",
      location: String(d.location || "Неизвестное расположение"),
      description: String(d.description || "Обнаружено повреждение"),
      estimatedCost: Math.max(0, Number(d.estimatedCost) || 0),
      confidence: Math.min(100, Math.max(0, Number(d.confidence) || 50)),
    }));

    const totalCost = damages.reduce((sum, d) => sum + d.estimatedCost, 0);
    
    let decision: DecisionOutcome = "human_review";
    if (validDecisions.includes(result.decision)) {
      decision = result.decision;
    } else if (totalCost < 180000 && damages.every(d => d.severity === "minor")) {
      decision = "auto_approve";
    } else if (totalCost > 630000 || damages.some(d => d.severity === "severe")) {
      decision = "escalate";
    }

    const overallSeverity: SeverityLevel = validSeverities.includes(result.overallSeverity) 
      ? result.overallSeverity 
      : damages.some(d => d.severity === "severe") ? "severe"
        : damages.some(d => d.severity === "moderate") ? "moderate"
        : "minor";

    return {
      damages,
      totalEstimatedCost: totalCost || result.totalEstimatedCost || 0,
      overallSeverity,
      decision,
      decisionReason: String(result.decisionReason || "Оценка выполнена на основе анализа нескольких изображений"),
      repairRecommendations: Array.isArray(result.repairRecommendations) 
        ? result.repairRecommendations.map(String)
        : [],
      vehicleInfo: result.vehicleInfo ? {
        make: result.vehicleInfo.make,
        model: result.vehicleInfo.model,
        year: result.vehicleInfo.year,
        color: result.vehicleInfo.color,
      } : undefined,
    };
  } catch (error) {
    console.error("Error analyzing multiple vehicle images:", error);
    throw new Error("Failed to analyze vehicle damage. Please try again.");
  }
}

export async function analyzeVehicleDamage(imageBase64: string): Promise<AssessmentResult> {
  try {
    const response = await openai.chat.completions.create({
      model: "gpt-4o",
      messages: [
        {
          role: "system",
          content: DAMAGE_ANALYSIS_PROMPT,
        },
        {
          role: "user",
          content: [
            {
              type: "text",
              text: "Пожалуйста, проанализируйте это изображение автомобиля на предмет повреждений и предоставьте полную оценку с ценами в российских рублях.",
            },
            {
              type: "image_url",
              image_url: {
                url: imageBase64,
              },
            },
          ],
        },
      ],
      max_completion_tokens: 4096,
      response_format: { type: "json_object" },
    });

    const content = response.choices[0]?.message?.content;
    if (!content) {
      throw new Error("No response from AI model");
    }

    const result = JSON.parse(content);
    
    // Validate and sanitize the response
    const validDamageTypes = ["dent", "scratch", "crack", "broken_light", "broken_mirror", "broken_window", "paint_damage", "rust", "bumper_damage", "structural_damage"];
    const validSeverities = ["minor", "moderate", "severe"];
    const validDecisions = ["auto_approve", "human_review", "escalate"];

    const damages: DamageItem[] = (result.damages || []).map((d: any) => ({
      type: validDamageTypes.includes(d.type) ? d.type : "scratch",
      severity: validSeverities.includes(d.severity) ? d.severity : "moderate",
      location: String(d.location || "Неизвестное расположение"),
      description: String(d.description || "Обнаружено повреждение"),
      estimatedCost: Math.max(0, Number(d.estimatedCost) || 0),
      confidence: Math.min(100, Math.max(0, Number(d.confidence) || 50)),
    }));

    const totalCost = damages.reduce((sum, d) => sum + d.estimatedCost, 0);
    
    // Determine decision based on cost and severity (thresholds in rubles)
    // 180,000₽ ≈ $2,000, 630,000₽ ≈ $7,000
    let decision: DecisionOutcome = "human_review";
    if (validDecisions.includes(result.decision)) {
      decision = result.decision;
    } else if (totalCost < 180000 && damages.every(d => d.severity === "minor")) {
      decision = "auto_approve";
    } else if (totalCost > 630000 || damages.some(d => d.severity === "severe")) {
      decision = "escalate";
    }

    const overallSeverity: SeverityLevel = validSeverities.includes(result.overallSeverity) 
      ? result.overallSeverity 
      : damages.some(d => d.severity === "severe") ? "severe"
        : damages.some(d => d.severity === "moderate") ? "moderate"
        : "minor";

    return {
      damages,
      totalEstimatedCost: totalCost || result.totalEstimatedCost || 0,
      overallSeverity,
      decision,
      decisionReason: String(result.decisionReason || "Оценка выполнена на основе обнаруженных повреждений"),
      repairRecommendations: Array.isArray(result.repairRecommendations) 
        ? result.repairRecommendations.map(String)
        : [],
      vehicleInfo: result.vehicleInfo ? {
        make: result.vehicleInfo.make,
        model: result.vehicleInfo.model,
        year: result.vehicleInfo.year,
        color: result.vehicleInfo.color,
      } : undefined,
    };
  } catch (error) {
    console.error("Error analyzing vehicle damage:", error);
    throw new Error("Failed to analyze vehicle damage. Please try again.");
  }
}
