export interface PredictionResponse {
  status: 'success'
  filename: string
  prediction: 'AI-Generated (Fake)' | 'Original (Real)'
  label_id: 0 | 1
  confidence: number
  probabilities: {
    real: number
    fake: number
  }
  processing_time_ms: number
  input_size?: {
    width: number
    height: number
  }
  gradcam_image: string
}
