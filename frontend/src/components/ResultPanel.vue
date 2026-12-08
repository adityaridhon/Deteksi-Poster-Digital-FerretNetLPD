<script setup lang="ts">
import { computed } from "vue";
import type { PredictionResponse } from "@/types/prediction";
import LoadingGif from "@/assets/laod.gif";

const props = defineProps<{
  result: PredictionResponse | null;
  inputCropUrl: string | null;
  loading: boolean;
  elapsedSec?: number;
}>();

const isFake = computed(() => props.result?.label_id === 1);
const confidencePercent = computed(() =>
  props.result ? (props.result.confidence * 100).toFixed(1) : "0.0",
);
const realPercent = computed(() =>
  props.result ? (props.result.probabilities.real * 100).toFixed(1) : "0.0",
);
const fakePercent = computed(() =>
  props.result ? (props.result.probabilities.fake * 100).toFixed(1) : "0.0",
);
const inputSizeLabel = computed(() => {
  const size = props.result?.input_size;
  return size ? `${size.width}×${size.height}` : "Terpilih";
});
</script>

<template>
  <section
    class="flex h-full flex-col rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
  >
    <header class="mb-4">
      <h2 class="text-lg font-semibold text-slate-800">
        Hasil Klasifikasi &amp; Grad-CAM
      </h2>
      <p class="mt-1 text-sm text-slate-500">
        Perbandingan patch input dengan area yang paling memengaruhi keputusan
        model.
      </p>
    </header>

    <div
      v-if="!result && !loading"
      class="flex flex-1 flex-col items-center justify-center rounded-xl border border-dashed border-slate-300 bg-slate-50/60 px-6 py-16 text-center"
    >
      <div
        class="mb-3 flex h-12 w-12 items-center justify-center rounded-full bg-slate-200 text-slate-500"
      >
        <svg
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          stroke-width="1.7"
          class="h-6 w-6"
        >
          <path d="M4 5h16v14H4z" stroke-linejoin="round" />
          <path
            d="m4 16 4.5-4.5 4 4L16 11l4 4"
            stroke-linecap="round"
            stroke-linejoin="round"
          />
          <circle cx="9" cy="8.5" r="1.4" />
        </svg>
      </div>
      <p class="text-sm font-medium text-slate-600">Belum ada hasil deteksi</p>
      <p class="mt-1 max-w-xs text-xs text-slate-400">
        Unggah poster, pilih ukuran input, lalu klik
        <span class="font-medium text-slate-500">Deteksi Area Terpilih</span>.
      </p>
    </div>

    <div
      v-else-if="loading"
      class="flex flex-1 items-center justify-center py-16"
    >
      <div class="flex flex-col items-center gap-3 text-slate-500">
        <img
          :src="LoadingGif"
          alt="Sedang memeriksa gambar"
          class="w-80 object-contain"
        />
        <p class="text-sm">
          Menjalankan inferensi…{{
            elapsedSec && elapsedSec > 0 ? ` (${elapsedSec} dtk)` : ""
          }}
        </p>
      </div>
    </div>

    <div v-else-if="result" class="flex flex-1 flex-col gap-5">
      <div class="flex flex-wrap items-center gap-3">
        <span
          class="inline-flex items-center gap-2 rounded-full px-4 py-1.5 text-sm font-semibold ring-1"
          :class="
            isFake
              ? 'bg-rose-50 text-rose-700 ring-rose-200'
              : 'bg-emerald-50 text-emerald-700 ring-emerald-200'
          "
        >
          <span
            class="h-2 w-2 rounded-full"
            :class="isFake ? 'bg-rose-500' : 'bg-emerald-500'"
          ></span>
          {{ isFake ? "Terindikasi AI (Fake)" : "Bukan AI (Real)" }}
        </span>
        <span class="text-xs text-slate-400">
          {{ (result.processing_time_ms / 1000).toFixed(3) }} detik ·
          {{ result.filename }}
        </span>
      </div>

      <div class="grid grid-cols-2 gap-3">
        <figure class="space-y-1.5">
          <figcaption class="text-xs font-medium text-slate-500">
            Input ({{ inputSizeLabel }})
          </figcaption>
          <img
            v-if="inputCropUrl"
            :src="inputCropUrl"
            :alt="`Input ${inputSizeLabel}`"
            class="aspect-square w-full rounded-lg border border-slate-200 bg-slate-50 object-contain"
          />
          <div
            v-else
            class="aspect-square w-full rounded-lg bg-slate-100"
          ></div>
        </figure>
        <figure class="space-y-1.5">
          <figcaption class="text-xs font-medium text-slate-500">
            Visualisasi Grad-CAM
          </figcaption>
          <img
            :src="result.gradcam_image"
            alt="Visualisasi Grad-CAM"
            class="aspect-square w-full rounded-lg border border-slate-200 bg-slate-50 object-contain"
          />
        </figure>
      </div>

      <div class="rounded-xl bg-slate-50 p-4">
        <div class="flex items-end justify-between">
          <div>
            <p
              class="text-xs font-medium uppercase tracking-wide text-slate-400"
            >
              Confidence
            </p>
            <p class="text-3xl font-bold text-slate-800">
              {{ confidencePercent }}%
            </p>
          </div>
          <p class="text-xs text-slate-500">Threshold 0.5</p>
        </div>
        <div
          class="mt-3 h-2.5 w-full overflow-hidden rounded-full bg-slate-200"
        >
          <div
            class="h-full rounded-full transition-all duration-700 ease-out"
            :class="isFake ? 'bg-rose-500' : 'bg-emerald-500'"
            :style="{ width: `${result.confidence * 100}%` }"
          ></div>
        </div>

        <dl class="mt-4 space-y-2 text-xs">
          <div class="flex items-center justify-between gap-2">
            <dt class="text-slate-500">Real</dt>
            <dd class="flex flex-1 items-center gap-2">
              <div
                class="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-200"
              >
                <div
                  class="h-full rounded-full bg-emerald-400"
                  :style="{ width: `${result.probabilities.real * 100}%` }"
                ></div>
              </div>
              <span class="w-12 text-right font-mono text-slate-600"
                >{{ realPercent }}%</span
              >
            </dd>
          </div>
          <div class="flex items-center justify-between gap-2">
            <dt class="text-slate-500">Fake</dt>
            <dd class="flex flex-1 items-center gap-2">
              <div
                class="h-1.5 flex-1 overflow-hidden rounded-full bg-slate-200"
              >
                <div
                  class="h-full rounded-full bg-rose-400"
                  :style="{ width: `${result.probabilities.fake * 100}%` }"
                ></div>
              </div>
              <span class="w-12 text-right font-mono text-slate-600"
                >{{ fakePercent }}%</span
              >
            </dd>
          </div>
        </dl>
      </div>
    </div>
  </section>
</template>
