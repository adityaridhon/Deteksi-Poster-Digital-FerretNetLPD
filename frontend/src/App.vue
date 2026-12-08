<script setup lang="ts">
import { computed, onBeforeUnmount, ref } from "vue";
import InteractiveCropper, {
  type CropMode,
} from "@/components/InteractiveCropper.vue";
import ResultPanel from "@/components/ResultPanel.vue";
import { predictCrop } from "@/services/api";
import type { PredictionResponse } from "@/types/prediction";
import Logo from "@/assets/logo.png";

const ACCEPTED_TYPES = ["image/jpeg", "image/png"];
const MAX_BYTES = 10 * 1024 * 1024;
const MIN_SIZE = 256;

const cropper = ref<InstanceType<typeof InteractiveCropper> | null>(null);

const imageUrl = ref<string | null>(null);
const originalFile = ref<File | null>(null);
const imageSize = ref<{ width: number; height: number } | null>(null);
const selectedCropMode = ref<CropMode>(256);
const inputCropUrl = ref<string | null>(null);
const result = ref<PredictionResponse | null>(null);
const loading = ref(false);
const elapsedSec = ref(0);
let loadingTimer: number | null = null;
const error = ref("");
const isDragging = ref(false);

const canUse512 = computed(
  () =>
    !!imageSize.value &&
    imageSize.value.width >= 512 &&
    imageSize.value.height >= 512,
);
const canUse1024 = computed(
  () =>
    !!imageSize.value &&
    imageSize.value.width >= 1024 &&
    imageSize.value.height >= 1024,
);
const isHeavyInput = computed(() => {
  if (!imageSize.value) return false;
  if (selectedCropMode.value === 1024) return true;
  if (selectedCropMode.value === "full") {
    return imageSize.value.width * imageSize.value.height >= 1_000_000;
  }
  return false;
});

onBeforeUnmount(() => {
  if (loadingTimer !== null) window.clearInterval(loadingTimer);
  if (imageUrl.value) URL.revokeObjectURL(imageUrl.value);
  if (inputCropUrl.value) URL.revokeObjectURL(inputCropUrl.value);
});

function measure(url: string): Promise<{ width: number; height: number }> {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.onload = () =>
      resolve({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => reject(new Error("Gambar tidak dapat dibaca."));
    img.src = url;
  });
}

async function handleFile(file: File | undefined) {
  error.value = "";
  if (!file) return;
  if (!ACCEPTED_TYPES.includes(file.type)) {
    error.value = "Format tidak didukung. Gunakan file JPG, JPEG, atau PNG.";
    return;
  }
  if (file.size > MAX_BYTES) {
    error.value = "Ukuran gambar melebihi batas 10 MB.";
    return;
  }

  const url = URL.createObjectURL(file);
  try {
    const size = await measure(url);
    if (size.width < MIN_SIZE || size.height < MIN_SIZE) {
      URL.revokeObjectURL(url);
      error.value = `Resolusi gambar minimal ${MIN_SIZE}×${MIN_SIZE} px (gambar ini ${size.width}×${size.height} px).`;
      return;
    }
    if (imageUrl.value) URL.revokeObjectURL(imageUrl.value);
    if (inputCropUrl.value) URL.revokeObjectURL(inputCropUrl.value);
    imageUrl.value = url;
    originalFile.value = file;
    imageSize.value = size;
    if (
      typeof selectedCropMode.value === "number" &&
      (size.width < selectedCropMode.value ||
        size.height < selectedCropMode.value)
    ) {
      selectedCropMode.value = 256;
    }
    inputCropUrl.value = null;
    result.value = null;
  } catch (err) {
    URL.revokeObjectURL(url);
    error.value = err instanceof Error ? err.message : "Gagal memuat gambar.";
  }
}

function onFileChange(event: Event) {
  const input = event.target as HTMLInputElement;
  handleFile(input.files?.[0]);
  input.value = "";
}

function onDrop(event: DragEvent) {
  isDragging.value = false;
  handleFile(event.dataTransfer?.files?.[0]);
}

async function runDetection() {
  if (!cropper.value) return;
  loading.value = true;
  elapsedSec.value = 0;
  loadingTimer = window.setInterval(() => {
    elapsedSec.value += 1;
  }, 1000);
  error.value = "";
  try {
    await new Promise((r) => requestAnimationFrame(() => r(undefined)));
    const blob = await cropper.value.getCropBlob();
    if (inputCropUrl.value) URL.revokeObjectURL(inputCropUrl.value);
    inputCropUrl.value = URL.createObjectURL(blob);
    const filename =
      selectedCropMode.value === "full"
        ? (originalFile.value?.name ??
          `full_${imageSize.value?.width ?? 0}x${imageSize.value?.height ?? 0}.png`)
        : `crop_${selectedCropMode.value}x${selectedCropMode.value}.png`;
    result.value = await predictCrop(blob, filename);
  } catch (err) {
    error.value =
      err instanceof Error ? err.message : "Terjadi kesalahan saat deteksi.";
  } finally {
    if (loadingTimer !== null) {
      window.clearInterval(loadingTimer);
      loadingTimer = null;
    }
    loading.value = false;
  }
}
</script>

<template>
  <div class="min-h-screen bg-blue-50 text-slate-800">
    <main class="mx-auto max-w-6xl px-4 py-10 sm:px-6 lg:py-8">
      <header class="mx-auto mb-8 max-w-3xl text-center">
        <div>
          <img
            :src="Logo"
            alt="Logo FerretNet"
            class="mx-auto mb-6 h-16 w-auto object-contain rounded-xl shadow-md"
          />
        </div>
        <h1
          class="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl"
        >
          Deteksi Poster Digital Hasil AI Generatif dengan FerretNet berbasis
          LPD
        </h1>
        <p class="mt-2 text-sm text-slate-500">
          Unggah gambar, pilih ukuran &amp; area input, lalu jalankan deteksi.
        </p>
      </header>

      <div class="grid items-stretch gap-6 lg:grid-cols-2">
        <section
          class="flex flex-col rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
        >
          <header class="mb-4">
            <h2 class="text-lg font-semibold text-slate-800">
              Input &amp; Area Seleksi
            </h2>
          </header>

          <div class="flex-1 space-y-4">
            <label
              v-if="!imageUrl"
              class="flex cursor-pointer flex-col items-center justify-center rounded-xl border-2 border-dashed px-6 py-14 text-center transition"
              :class="
                isDragging
                  ? 'border-indigo-400 bg-indigo-50'
                  : 'border-slate-300 bg-slate-50/60 hover:border-indigo-300 hover:bg-indigo-50/40'
              "
              @dragover.prevent="isDragging = true"
              @dragenter.prevent="isDragging = true"
              @dragleave.prevent="isDragging = false"
              @drop.prevent="onDrop"
            >
              <input
                ref="fileInput"
                type="file"
                accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                class="sr-only"
                @change="onFileChange"
              />
              <div
                class="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-indigo-100 text-indigo-600"
              >
                <svg
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  stroke-width="1.7"
                  class="h-6 w-6"
                >
                  <path
                    d="M12 16V4m0 0 4 4m-4-4-4 4"
                    stroke-linecap="round"
                    stroke-linejoin="round"
                  />
                  <path
                    d="M4 16v2a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-2"
                    stroke-linecap="round"
                  />
                </svg>
              </div>
              <p class="text-sm font-medium text-slate-700">
                Tarik &amp; lepas poster di sini, atau klik untuk memilih
              </p>
              <p class="mt-1 text-xs text-slate-400">
                JPG, JPEG, PNG · maks. 10 MB · min. 256×256 px
              </p>
            </label>

            <template v-else>
              <div class="flex flex-wrap items-center justify-between gap-2">
                <p class="text-xs text-slate-500">
                  Ukuran asli: {{ imageSize?.width }}×{{ imageSize?.height }} px
                </p>
                <div class="flex items-center gap-2">
                  <label class="flex items-center gap-1.5 text-xs text-slate-600">
                    <span class="font-medium">Ukuran Input:</span>
                    <select
                      v-model="selectedCropMode"
                      class="rounded-lg border border-slate-300 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 focus:border-indigo-500 focus:outline-none"
                    >
                      <option :value="256">256 × 256 px</option>
                      <option :value="512" :disabled="!canUse512">
                        512 × 512 px{{ canUse512 ? "" : " (gambar < 512)" }}
                      </option>
                      <option :value="1024" :disabled="!canUse1024">
                        1024 × 1024 px{{ canUse1024 ? "" : " (gambar < 1024)" }}
                      </option>
                      <option value="full">
                        Full Size ({{ imageSize?.width }}×{{
                          imageSize?.height
                        }})
                      </option>
                    </select>
                  </label>
                  <label
                    class="cursor-pointer rounded-lg border border-slate-300 px-3 py-1.5 text-xs font-medium text-slate-600 transition hover:bg-slate-50"
                  >
                    Ganti gambar
                    <input
                      type="file"
                      accept=".jpg,.jpeg,.png,image/jpeg,image/png"
                      class="sr-only"
                      @change="onFileChange"
                    />
                  </label>
                </div>
              </div>
              <p
                v-if="isHeavyInput"
                class="rounded-lg border border-amber-200 bg-amber-50 px-3 py-2 text-xs text-amber-800"
              >
                Catatan komputasi: Resolusi besar pada CPU lokal membutuhkan
                waktu inferensi dan penggunaan RAM lebih tinggi.
              </p>
              <InteractiveCropper
                ref="cropper"
                :src="imageUrl"
                :crop-mode="selectedCropMode"
                :original-file="originalFile"
              />
            </template>
          </div>

          <div class="mt-5 space-y-3">
            <button
              type="button"
              class="flex w-full items-center justify-center gap-2 rounded-xl px-4 py-3 text-sm font-semibold text-white transition"
              :class="
                !imageUrl || loading
                  ? 'cursor-not-allowed bg-slate-300'
                  : 'bg-indigo-600 hover:bg-indigo-700 active:bg-indigo-800'
              "
              :disabled="!imageUrl || loading"
              @click="runDetection"
            >
              {{ loading ? "Mendeteksi…" : "Deteksi Area Terpilih" }}
            </button>

            <div
              v-if="error"
              class="flex items-start gap-2 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2.5 text-sm text-rose-700"
              role="alert"
            >
              <svg
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                stroke-width="1.8"
                class="mt-0.5 h-4 w-4 shrink-0"
              >
                <circle cx="12" cy="12" r="9" />
                <path d="M12 8v5m0 3h.01" stroke-linecap="round" />
              </svg>
              <span>{{ error }}</span>
            </div>
          </div>
        </section>

        <ResultPanel
          :result="result"
          :input-crop-url="inputCropUrl"
          :loading="loading"
          :elapsed-sec="elapsedSec"
        />
      </div>
    </main>
  </div>
</template>
