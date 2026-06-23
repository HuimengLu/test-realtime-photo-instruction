export interface DetectedObject {
  class: string;
  score: number;
  bbox: [number, number, number, number]; // [x, y, width, height]
}

export interface GuidanceState {
  message: string;
  type: 'good' | 'warning' | 'danger' | 'info';
  priority: number;
  details: {
    objectName: string;
    confidence: number;
    coverage: number;
    centered: boolean;
    touchesEdge: boolean;
  } | null;
}

export interface SavedPhoto {
  id: string;
  timestamp: string;
  dataUrl: string;
  objectDetected: string;
  confidence: number;
  guidanceAtCapture: string;
}
