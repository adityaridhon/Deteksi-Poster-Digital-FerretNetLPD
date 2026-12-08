import type { PredictionResponse } from "@/types/prediction";

const API_BASE = import.meta.env.VITE_API_BASE_URL ?? "http://localhost:8000";

export async function predictCrop(
  blob: Blob,
  filename = "crop_256x256.png",
  timeoutMs = 120_000,
): Promise<PredictionResponse> {
  const form = new FormData();
  form.append("file", blob, filename);

  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  let response: Response;
  try {
    response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      body: form,
      signal: controller.signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error(
        "Waktu inferensi melebihi batas (120 detik). Coba gunakan ukuran crop lebih kecil (256 atau 512).",
      );
    }
    throw new Error(
      "Tidak dapat terhubung ke backend. Pastikan server FastAPI berjalan di port 8000.",
    );
  } finally {
    window.clearTimeout(timer);
  }

  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(
      body?.detail ?? `Permintaan gagal (HTTP ${response.status}).`,
    );
  }

  return response.json() as Promise<PredictionResponse>;
}
