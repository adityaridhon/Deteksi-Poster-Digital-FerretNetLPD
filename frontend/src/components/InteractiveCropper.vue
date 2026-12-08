<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from "vue";

export type CropMode = 256 | 512 | 1024 | "full";

const props = defineProps<{
  src: string;
  cropMode: CropMode;
  originalFile?: File | null;
}>();

const imgEl = ref<HTMLImageElement | null>(null);
const wrapperEl = ref<HTMLElement | null>(null);
const previewCanvas = ref<HTMLCanvasElement | null>(null);

const naturalWidth = ref(0);
const naturalHeight = ref(0);
const displayWidth = ref(0);
const cropX = ref(0);
const cropY = ref(0);

const isFull = computed(() => props.cropMode === "full");
const cropDim = computed(() =>
  isFull.value ? 0 : (props.cropMode as number),
);

const scale = computed(() =>
  naturalWidth.value ? displayWidth.value / naturalWidth.value : 0,
);
const boxSize = computed(() => cropDim.value * scale.value);
const maxX = computed(() =>
  isFull.value ? 0 : Math.max(0, naturalWidth.value - cropDim.value),
);
const maxY = computed(() =>
  isFull.value ? 0 : Math.max(0, naturalHeight.value - cropDim.value),
);
const ready = computed(() =>
  isFull.value
    ? naturalWidth.value >= 256 && naturalHeight.value >= 256
    : naturalWidth.value >= cropDim.value &&
      naturalHeight.value >= cropDim.value,
);
const coordsLabel = computed(() =>
  isFull.value
    ? `Full Size: ${naturalWidth.value}×${naturalHeight.value} px (1:1)`
    : `X: ${Math.round(cropX.value)}px, Y: ${Math.round(cropY.value)}px | Crop: ${cropDim.value}×${cropDim.value} px (1:1)`,
);
const boxStyle = computed(() => ({
  left: `${cropX.value * scale.value}px`,
  top: `${cropY.value * scale.value}px`,
  width: `${boxSize.value}px`,
  height: `${boxSize.value}px`,
}));

const clamp = (value: number, min: number, max: number) =>
  Math.min(Math.max(value, min), max);

function measure() {
  if (imgEl.value) displayWidth.value = imgEl.value.clientWidth;
}

function centerCrop() {
  if (isFull.value) {
    cropX.value = 0;
    cropY.value = 0;
    return;
  }
  cropX.value = clamp(
    Math.round((naturalWidth.value - cropDim.value) / 2),
    0,
    maxX.value,
  );
  cropY.value = clamp(
    Math.round((naturalHeight.value - cropDim.value) / 2),
    0,
    maxY.value,
  );
}

function onImageLoad() {
  const img = imgEl.value;
  if (!img) return;
  naturalWidth.value = img.naturalWidth;
  naturalHeight.value = img.naturalHeight;
  measure();
  centerCrop();
}

let dragging = false;
let startPointer = { x: 0, y: 0 };
let startCrop = { x: 0, y: 0 };

function onPointerDown(event: PointerEvent) {
  if (!ready.value || isFull.value) return;
  dragging = true;
  startPointer = { x: event.clientX, y: event.clientY };
  startCrop = { x: cropX.value, y: cropY.value };
  (event.currentTarget as HTMLElement).setPointerCapture(event.pointerId);
  event.preventDefault();
}

function onPointerMove(event: PointerEvent) {
  if (!dragging || !scale.value) return;
  cropX.value = clamp(
    startCrop.x + (event.clientX - startPointer.x) / scale.value,
    0,
    maxX.value,
  );
  cropY.value = clamp(
    startCrop.y + (event.clientY - startPointer.y) / scale.value,
    0,
    maxY.value,
  );
}

function onPointerUp(event: PointerEvent) {
  if (!dragging) return;
  dragging = false;
  (event.currentTarget as HTMLElement).releasePointerCapture?.(event.pointerId);
}

function drawPreview() {
  const canvas = previewCanvas.value;
  const img = imgEl.value;
  if (!canvas || !img || !ready.value) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  if (isFull.value) {
    const maxSide = 256;
    const ratio = Math.min(
      maxSide / naturalWidth.value,
      maxSide / naturalHeight.value,
    );
    canvas.width = Math.max(1, Math.round(naturalWidth.value * ratio));
    canvas.height = Math.max(1, Math.round(naturalHeight.value * ratio));
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    return;
  }

  canvas.width = 256;
  canvas.height = 256;
  ctx.drawImage(
    img,
    Math.round(cropX.value),
    Math.round(cropY.value),
    cropDim.value,
    cropDim.value,
    0,
    0,
    256,
    256,
  );
}

watch(
  () => props.cropMode,
  () => {
    centerCrop();
  },
);

watch([cropX, cropY, naturalWidth, () => props.cropMode], drawPreview, {
  flush: "post",
});

async function getCropBlob(): Promise<Blob> {
  const img = imgEl.value;
  if (!img || !ready.value) {
    throw new Error("Pilih area terlebih dahulu.");
  }

  if (isFull.value) {
    if (props.originalFile) {
      return props.originalFile;
    }
    const canvas = document.createElement("canvas");
    canvas.width = naturalWidth.value;
    canvas.height = naturalHeight.value;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas tidak tersedia di browser ini.");
    ctx.drawImage(img, 0, 0, naturalWidth.value, naturalHeight.value);
    return new Promise<Blob>((resolve, reject) => {
      canvas.toBlob(
        (blob) =>
          blob ? resolve(blob) : reject(new Error("Gagal memproses gambar.")),
        "image/png",
      );
    });
  }

  const canvas = document.createElement("canvas");
  canvas.width = cropDim.value;
  canvas.height = cropDim.value;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas tidak tersedia di browser ini.");
  // 1:1 native pixel mapping — no resizing or interpolation.
  ctx.drawImage(
    img,
    Math.round(cropX.value),
    Math.round(cropY.value),
    cropDim.value,
    cropDim.value,
    0,
    0,
    cropDim.value,
    cropDim.value,
  );
  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob(
      (blob) =>
        blob ? resolve(blob) : reject(new Error("Gagal membuat crop PNG.")),
      "image/png",
    );
  });
}

defineExpose({ getCropBlob, ready });

let observer: ResizeObserver | null = null;

onMounted(() => {
  observer = new ResizeObserver(measure);
  if (imgEl.value) observer.observe(imgEl.value);
});

onBeforeUnmount(() => observer?.disconnect());
</script>

<template>
  <div class="space-y-3 flex flex-col justify-center">
    <div
      ref="wrapperEl"
      class="relative inline-block max-w-full mx-auto touch-none select-none overflow-hidden rounded-xl bg-slate-900/5"
    >
      <img
        ref="imgEl"
        :src="props.src"
        alt="Poster yang diunggah"
        draggable="false"
        class="block max-h-115 w-auto max-w-full object-contain"
        @load="onImageLoad"
      />
      <div
        v-if="ready && !isFull"
        class="absolute cursor-move border-2 border-white shadow-[0_0_0_9999px_rgba(15,23,42,0.55)]"
        :style="boxStyle"
        @pointerdown="onPointerDown"
        @pointermove="onPointerMove"
        @pointerup="onPointerUp"
        @pointercancel="onPointerUp"
      >
        <span
          class="absolute left-1/2 top-1.5 -translate-x-1/2 whitespace-nowrap rounded bg-slate-900/80 px-2 py-0.5 text-[10px] font-semibold tracking-wide text-white"
        >
          {{ cropDim }} × {{ cropDim }}
        </span>
        <span
          class="absolute left-1 top-1 h-2 w-2 rounded-full bg-white"
        ></span>
        <span
          class="absolute right-1 top-1 h-2 w-2 rounded-full bg-white"
        ></span>
        <span
          class="absolute bottom-1 left-1 h-2 w-2 rounded-full bg-white"
        ></span>
        <span
          class="absolute bottom-1 right-1 h-2 w-2 rounded-full bg-white"
        ></span>
      </div>
    </div>

    <div class="flex flex-wrap items-center justify-between gap-3">
      <span
        class="rounded-full bg-slate-100 px-3 py-1 font-mono text-xs text-slate-600"
        :class="{ 'opacity-50': !ready }"
      >
        {{ coordsLabel }}
      </span>
      <div class="flex items-center gap-2">
        <canvas
          ref="previewCanvas"
          class="h-32 w-32 rounded-md border border-slate-200 bg-slate-50 object-contain"
          aria-label="Pratinjau input"
        ></canvas>
        <span class="text-[11px] leading-tight text-slate-500">
          Pratinjau<br />{{
            isFull ? `Full (${naturalWidth}×${naturalHeight})` : `1:1 (${cropDim}×${cropDim})`
          }}
        </span>
      </div>
    </div>
  </div>
</template>
