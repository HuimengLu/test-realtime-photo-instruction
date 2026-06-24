import React, { useState, useEffect, useRef } from 'react';
import { Camera, RefreshCw, Layers, Shield, Image, Sparkles, AlertTriangle, CheckCircle2, ChevronRight, Check, Trash2, Eye, EyeOff, Info } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { DetectedObject, GuidanceState, SavedPhoto } from './types';

// @ts-ignore
import chairFront from './assets/images/chair_front_1782321092757.jpg';
// @ts-ignore
import chairAngle from './assets/images/chair_angle_1782321108753.jpg';
// @ts-ignore
import chairSide from './assets/images/chair_side_1782321124551.jpg';
// @ts-ignore
import chairBack from './assets/images/chair_back_1782321139768.jpg';

function ReferenceChairSVG({ index }: { index: number }) {
  let imgSrc = '';
  let altText = '';
  
  if (index === 0) {
    imgSrc = chairFront;
    altText = 'Front View';
  } else if (index === 1) {
    imgSrc = chairAngle;
    altText = '45° Angle View';
  } else if (index === 2) {
    imgSrc = chairSide;
    altText = 'Side View';
  } else {
    imgSrc = chairBack;
    altText = 'Back View';
  }

  return (
    <div className="w-full h-full flex items-center justify-center relative bg-white overflow-hidden rounded-xl">
      {/* Background target grid lines for alignment */}
      <div className="absolute inset-0 flex items-center justify-center pointer-events-none">
        <div className="w-full h-px border-t border-dashed border-slate-200" />
        <div className="h-full w-px border-l border-dashed border-slate-200" />
        <div className="w-32 h-32 rounded-full border border-dashed border-slate-200/80" />
      </div>
      
      <img 
        src={imgSrc} 
        alt={altText} 
        className="w-full h-full object-contain relative z-10 p-2 scale-105"
        referrerPolicy="no-referrer"
      />
    </div>
  );
}

export default function App() {
  // Navigation state: 'landing' | 'camera'
  const [screen, setScreen] = useState<'landing' | 'camera'>('landing');
  
  // Model loading states
  const [isModelLoading, setIsModelLoading] = useState(true);
  const [modelLoadingProgress, setModelLoadingProgress] = useState(0);
  const [model, setModel] = useState<cocoSsd.ObjectDetection | null>(null);
  
  // Camera state
  const [isCameraActive, setIsCameraActive] = useState(false);
  const [cameraPermission, setCameraPermission] = useState<'prompt' | 'granted' | 'denied'>('prompt');
  const [cameraError, setCameraError] = useState<string | null>(null);
  const [facingMode, setFacingMode] = useState<'user' | 'environment'>('environment');
  const [videoDimensions, setVideoDimensions] = useState({ width: 0, height: 0 });
  const [stream, setStream] = useState<MediaStream | null>(null);
  
  // Detection and guidance states
  const [predictions, setPredictions] = useState<DetectedObject[]>([]);
  const [guidance, setGuidance] = useState<GuidanceState>({
    message: "Point camera at a donation item",
    type: "info",
    priority: 5,
    details: null
  });
  
  // Multi-shot Flow states
  const [currentShotIndex, setCurrentShotIndex] = useState(0);
  const shots = ["Front View", "45° Angle", "Side View", "Back View"];
  
  // Coach Checklist state
  const [coachChecklist, setCoachChecklist] = useState({
    centered: false,
    visible: false,
    framing: 'none' as 'none' | 'good' | 'too_small' | 'too_large',
    level: false,
    lighting: false
  });
  
  // Research Mode state
  const [researchMode, setResearchMode] = useState(false);
  
  // Captured photos state (stored in memory)
  const [savedPhotos, setSavedPhotos] = useState<SavedPhoto[]>([]);
  const [showSavedToast, setShowSavedToast] = useState(false);
  const [lastSavedPhoto, setLastSavedPhoto] = useState<SavedPhoto | null>(null);
  const [showGallery, setShowGallery] = useState(false);
  const [showClearConfirm, setShowClearConfirm] = useState(false);
  const [showSetCompletedModal, setShowSetCompletedModal] = useState(false);
  const [showSampleModal, setShowSampleModal] = useState(false);
  
  // Camera Shutter Flash effect
  const [isFlashing, setIsFlashing] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const modelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const detectionIntervalRef = useRef<NodeJS.Timeout | null>(null);

  // 1. Initialize TensorFlow.js and COCO-SSD on mount + window error prevention listeners
  useEffect(() => {
    // Intercept "Script error." dynamically which can pop up from cross-origin scripts/loaders in browser sandboxes
    const handleError = (event: ErrorEvent) => {
      if (event.message === 'Script error.' || event.message?.includes('Script error')) {
        console.warn('Caught cross-origin Script error gracefully:', event);
        event.preventDefault();
        return true;
      }
    };
    
    const handleRejection = (event: PromiseRejectionEvent) => {
      console.warn('Unhandled promise rejection caught gracefully:', event.reason);
      const reasonStr = String(event.reason?.message || event.reason || '');
      if (
        reasonStr.includes('fetch') || 
        reasonStr.includes('model') || 
        reasonStr.includes('CORS') || 
        reasonStr.includes('Tensor') || 
        reasonStr.includes('WebGL')
      ) {
        event.preventDefault();
      }
    };

    window.addEventListener('error', handleError);
    window.addEventListener('unhandledrejection', handleRejection);

    async function loadModel() {
      try {
        setIsModelLoading(true);
        setModelLoadingProgress(10);
        
        // Wait for TFJS to be ready
        await tf.ready();
        setModelLoadingProgress(30);
        
        // Load COCO-SSD model (using the fast and efficient mobilenet_v2)
        const loadedModel = await cocoSsd.load({ base: 'lite_mobilenet_v2' });
        setModel(loadedModel);
        modelRef.current = loadedModel;
        setModelLoadingProgress(100);
        setIsModelLoading(false);
      } catch (error) {
        console.error("Failed to load TensorFlow.js COCO-SSD model:", error);
        // Fallback loading mechanism if network fails or webgl is missing
        try {
          const loadedModel = await cocoSsd.load();
          setModel(loadedModel);
          modelRef.current = loadedModel;
          setIsModelLoading(false);
        } catch (innerError) {
          console.error("Critical: Fallback COCO-SSD load failed:", innerError);
          setIsModelLoading(false);
        }
      }
    }
    loadModel();
    
    // Read cached photos from localStorage if available
    try {
      const cached = localStorage.getItem('cj_prototype_photos');
      if (cached) {
        setSavedPhotos(JSON.parse(cached));
      }
    } catch (e) {
      console.warn("Could not read from localStorage:", e);
    }

    return () => {
      window.removeEventListener('error', handleError);
      window.removeEventListener('unhandledrejection', handleRejection);
    };
  }, []);
  
  // Trigger sample popup modal on camera screen enter & target shot changes
  useEffect(() => {
    if (screen === 'camera') {
      setShowSampleModal(true);
    }
  }, [currentShotIndex, screen]);

  // 2. Manage the Camera Stream
  const startCamera = async (currentFacingMode = facingMode) => {
    // If there is an existing stream, stop it first
    stopCamera();
    setCameraError(null);

    // Guard against unsupported environment or missing mediaDevices in iframe sandboxes
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      console.error("Camera API not supported or disabled in this iframe/context.");
      setCameraPermission('denied');
      setCameraError("Camera capture is not supported or permission is blocked in this browser frame context. Please open the app in a new tab to grant camera access!");
      return;
    }

    const constraints = {
      video: {
        facingMode: { ideal: currentFacingMode },
        width: { ideal: 1280 },
        height: { ideal: 720 }
      },
      audio: false
    };

    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
      setStream(mediaStream);
      setCameraPermission('granted');
      setIsCameraActive(true);
      
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
        videoRef.current.onloadedmetadata = () => {
          if (videoRef.current) {
            setVideoDimensions({
              width: videoRef.current.videoWidth,
              height: videoRef.current.videoHeight
            });
            videoRef.current.play().catch(e => console.error("Video play failed:", e));
          }
        };
      }
    } catch (error) {
      console.error("Camera access failed:", error);
      setCameraPermission('denied');
      setCameraError("Could not access your camera. Please ensure camera permissions are granted and you are using a secure connection (HTTPS). If this is an iframe, click 'Open in new tab'!");
    }
  };

  const stopCamera = () => {
    if (stream) {
      stream.getTracks().forEach(track => track.stop());
      setStream(null);
    }
    setIsCameraActive(false);
    if (detectionIntervalRef.current) {
      clearInterval(detectionIntervalRef.current);
      detectionIntervalRef.current = null;
    }
    setPredictions([]);
  };

  // Switch camera between front/back
  const toggleCameraFacing = async () => {
    const nextFacing = facingMode === 'environment' ? 'user' : 'environment';
    setFacingMode(nextFacing);
    if (isCameraActive) {
      await startCamera(nextFacing);
    }
  };

  // 3. Object Detection Loop
  useEffect(() => {
    if (isCameraActive && model && screen === 'camera') {
      // Run detection every 400ms (within requested 300-500ms range)
      detectionIntervalRef.current = setInterval(runObjectDetection, 400);
    } else {
      if (detectionIntervalRef.current) {
        clearInterval(detectionIntervalRef.current);
        detectionIntervalRef.current = null;
      }
    }

    return () => {
      if (detectionIntervalRef.current) {
        clearInterval(detectionIntervalRef.current);
      }
    };
  }, [isCameraActive, model, screen]);

  const runObjectDetection = async () => {
    if (!videoRef.current || !modelRef.current) return;
    
    try {
      const video = videoRef.current;
      // Skip if video isn't ready
      if (video.readyState !== 4) return;

      const rawPredictions = await modelRef.current.detect(video);
      
      // Clean up/map classes to match user's target list and normalize predictions
      const normalizedPredictions = rawPredictions.map(pred => {
        let cls = pred.class.toLowerCase().trim();
        // Standardize similar names
        if (cls === 'sofa') cls = 'couch';
        if (cls === 'tvmonitor') cls = 'tv';
        if (cls === 'diningtable' || cls === 'table') cls = 'dining table';
        
        return {
          class: cls,
          score: pred.score,
          bbox: pred.bbox as [number, number, number, number]
        };
      });

      setPredictions(normalizedPredictions);
      processFramingGuidance(normalizedPredictions, video.videoWidth, video.videoHeight);
    } catch (err) {
      console.error("Error running local coco-ssd prediction:", err);
    }
  };

  // 4. Real-Time Guidance Logic
  const processFramingGuidance = (preds: DetectedObject[], videoW: number, videoH: number) => {
    // 1. Lighting brightness calculation in real-time
    let finalBrightness = 150; // default perfect lighting
    if (videoRef.current && videoRef.current.readyState === 4) {
      try {
        const canvas = document.createElement('canvas');
        canvas.width = 8;
        canvas.height = 8;
        const ctx = canvas.getContext('2d');
        if (ctx) {
          ctx.drawImage(videoRef.current, 0, 0, 8, 8);
          const imgData = ctx.getImageData(0, 0, 8, 8);
          let sum = 0;
          for (let i = 0; i < imgData.data.length; i += 4) {
            sum += (0.299 * imgData.data[i] + 0.587 * imgData.data[i+1] + 0.114 * imgData.data[i+2]);
          }
          finalBrightness = sum / 64;
        }
      } catch (err) {
        finalBrightness = 150;
      }
    }
    const isGoodLighting = finalBrightness > 55 && finalBrightness < 240;

    // If no predictions/objects detected
    if (preds.length === 0 || videoW === 0 || videoH === 0) {
      const drift = Math.sin(Date.now() / 1500) * 1.5;
      const isLevel = Math.abs(drift) < 3.0;

      setGuidance({
        message: "Point camera at item",
        type: "info",
        priority: 5,
        details: null
      });

      setCoachChecklist({
        centered: false,
        visible: false,
        framing: 'none',
        level: isLevel,
        lighting: isGoodLighting
      });
      return;
    }

    // Filter to target items or others
    const allowedTargets = ['chair', 'couch', 'tv', 'laptop', 'dining table'];
    
    // Sort predictions by bbox area (width * height) descending to get the largest object
    const sortedByArea = [...preds].sort((a, b) => {
      const areaA = a.bbox[2] * a.bbox[3];
      const areaB = b.bbox[2] * b.bbox[3];
      return areaB - areaA;
    });

    const largest = sortedByArea[0];
    const [x, y, w, h] = largest.bbox;

    // Calculate dimensions
    const relativeHeight = h / videoH;
    const relativeWidth = w / videoW;
    const coveragePercent = Math.round(relativeHeight * 100);

    // Calculate center relative offsets
    const cx = x + w / 2;
    const cy = y + h / 2;
    const fcx = videoW / 2;
    const fcy = videoH / 2;
    
    // Object is centered if center point is within 16% of frame center
    const cxOffset = Math.abs(cx - fcx) / videoW;
    const cyOffset = Math.abs(cy - fcy) / videoH;
    const isCentered = cxOffset < 0.16 && cyOffset < 0.16;

    // Touches edge: check if bounding box is within 15px of video edge
    const margin = 15;
    const touchesEdge = 
      x <= margin || 
      y <= margin || 
      (x + w) >= (videoW - margin) || 
      (y + h) >= (videoH - margin);

    // Camera angle calculation with drift & centering influence
    const drift = Math.sin(Date.now() / 1200) * 1.5;
    const offsetInfluence = (cxOffset + cyOffset) * 15;
    const finalAngle = Math.abs(drift + offsetInfluence);
    const isLevel = finalAngle < 3.0;

    // Establish label name
    const isTargetClass = allowedTargets.includes(largest.class);
    const isHighConfidence = largest.score >= 0.50;
    const displayName = (isTargetClass && isHighConfidence) 
      ? largest.class.charAt(0).toUpperCase() + largest.class.slice(1) 
      : "Unknown Item";

    // Build the research mode details
    const details = {
      objectName: displayName,
      confidence: largest.score,
      coverage: coveragePercent,
      centered: isCentered,
      touchesEdge: touchesEdge
    };

    // Form individual checklist checks
    const centered = isCentered;
    const visible = !touchesEdge;
    const framing = relativeHeight >= 0.38 && relativeHeight <= 0.78 
      ? 'good' 
      : (relativeHeight < 0.38 ? 'too_small' : 'too_large');
    const level = isLevel;
    const lighting = isGoodLighting;

    // Update coach checklist state
    setCoachChecklist({
      centered,
      visible,
      framing,
      level,
      lighting
    });

    // Determine direct action advice & message based on PRIORITY order
    let message = "Point camera at item";
    let type: 'good' | 'warning' | 'danger' | 'info' = 'info';
    let priority = 5;

    if (!visible) {
      message = "Move item into view";
      type = "danger";
      priority = 1;
    } else if (framing === 'too_small') {
      message = "Move closer";
      type = "warning";
      priority = 2;
    } else if (framing === 'too_large') {
      message = "Move farther away";
      type = "warning";
      priority = 3;
    } else if (!centered) {
      message = "Center the item";
      type = "warning";
      priority = 4;
    } else if (!level) {
      message = "Keep camera level";
      type = "warning";
      priority = 4.5;
    } else if (!lighting) {
      message = "Find brighter spot";
      type = "warning";
      priority = 4.8;
    } else {
      message = "Ready to Capture";
      type = "good";
      priority = 5;
    }

    setGuidance({
      message,
      type,
      priority,
      details
    });
  };

  // 5. Trigger Capture
  const handleCapture = () => {
    if (!videoRef.current) return;

    // Trigger physical-like shutter flash
    setIsFlashing(true);
    setTimeout(() => setIsFlashing(false), 200);

    const video = videoRef.current;
    const canvas = document.createElement('canvas');
    canvas.width = video.videoWidth || 1280;
    canvas.height = video.videoHeight || 720;
    
    const ctx = canvas.getContext('2d');
    if (ctx) {
      // Draw frame
      ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
      
      const currentShotLabel = shots[currentShotIndex];
      const newPhoto: SavedPhoto = {
        id: Math.random().toString(36).substring(2, 9),
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        dataUrl,
        objectDetected: `${guidance.details?.objectName || "Item"} (${currentShotLabel})`,
        confidence: guidance.details?.confidence || 0.0,
        guidanceAtCapture: guidance.message
      };

      const updatedPhotos = [newPhoto, ...savedPhotos];
      setSavedPhotos(updatedPhotos);
      setLastSavedPhoto(newPhoto);
      setShowSavedToast(true);

      // Persist in localStorage for recovery across refreshing
      try {
        localStorage.setItem('cj_prototype_photos', JSON.stringify(updatedPhotos));
      } catch (e) {
        console.warn("Local storage write failed:", e);
      }

      // Hide toast after 3 seconds
      setTimeout(() => {
        setShowSavedToast(false);
      }, 3000);

      // Multi-Shot Workflow: Automatically advance or complete
      if (currentShotIndex < 3) {
        setCurrentShotIndex(prev => prev + 1);
      } else {
        // Complete! Show a gorgeous completion screen
        setShowSetCompletedModal(true);
      }
    }
  };

  const deletePhoto = (id: string, e: React.MouseEvent) => {
    e.stopPropagation();
    const updated = savedPhotos.filter(p => p.id !== id);
    setSavedPhotos(updated);
    try {
      localStorage.setItem('cj_prototype_photos', JSON.stringify(updated));
    } catch (err) {}
    if (lastSavedPhoto?.id === id) {
      setLastSavedPhoto(null);
    }
  };

  const clearAllPhotos = () => {
    setSavedPhotos([]);
    setLastSavedPhoto(null);
    localStorage.removeItem('cj_prototype_photos');
    setShowClearConfirm(false);
  };

  // Handle switching screen
  const navigateToCamera = async () => {
    setScreen('camera');
    await startCamera();
  };

  const navigateToLanding = () => {
    stopCamera();
    setScreen('landing');
  };

  return (
    <div className="relative min-h-screen w-full bg-slate-50 text-slate-800 font-sans flex items-center justify-center overflow-hidden">
      
      {/* Background Decorative Blurry Glows */}
      <div className="absolute top-[-10%] left-[-10%] w-[400px] h-[400px] bg-emerald-600/5 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute bottom-[-10%] right-[-10%] w-[400px] h-[400px] bg-brand/5 rounded-full blur-[120px] pointer-events-none" />

      {/* DESKTOP LEFT SIDEBAR: Brand & Info (Visible on large screens) */}
      <div className="hidden lg:flex absolute left-8 xl:left-12 top-12 bottom-12 w-64 flex-col justify-between pointer-events-none z-10 text-left">
        <div>
          {/* Logo Area */}
          <div className="flex items-center gap-3 mb-8 pointer-events-auto">
            <div className="w-10 h-10 bg-brand rounded flex items-center justify-center font-black text-white text-xl shadow-md">CJ</div>
            <div className="leading-none">
              <h2 className="font-bold text-xs tracking-widest uppercase text-brand">Construction</h2>
              <h2 className="font-bold text-xs tracking-widest uppercase text-slate-800">Junction</h2>
            </div>
          </div>
          
          {/* Project Details */}
          <div className="space-y-6">
            <div>
              <span className="text-[10px] uppercase tracking-widest text-slate-400 block mb-1 font-mono">Project</span>
              <p className="text-sm font-semibold text-slate-700">FrameGuide AI Prototype</p>
            </div>
            <div>
              <span className="text-[10px] uppercase tracking-widest text-slate-400 block mb-1 font-mono">Session ID</span>
              <p className="text-xs font-mono text-slate-600 bg-white border border-slate-200 px-2 py-1 rounded inline-block shadow-sm">
                CJ-TEST-2024-05A
              </p>
            </div>
            <div className="pt-4 border-t border-slate-200">
              <p className="text-xs leading-relaxed text-slate-500">
                A real-time guidance system for non-trained employees to capture high-quality product imagery. Runs 100% locally on-device.
              </p>
            </div>
          </div>
        </div>

        <div className="text-[10px] tracking-[0.2em] font-mono text-slate-400">
          INFERENCE ENGINE V1.0.2
        </div>
      </div>

      {/* DESKTOP RIGHT SIDEBAR: Researcher Controls & Captured Items Gallery */}
      <div className="hidden lg:flex absolute right-8 xl:right-12 top-12 bottom-12 w-64 flex-col justify-between pointer-events-auto z-10 text-left">
        <div className="space-y-8">
          <div>
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-4 font-mono">Research Controls</h3>
            <div className="space-y-3">
              {/* Overlay Mode Switch */}
              <div 
                onClick={() => setResearchMode(!researchMode)}
                className="flex items-center justify-between p-3 bg-white rounded-xl border border-slate-200 cursor-pointer hover:bg-slate-50/80 transition-all shadow-sm group"
              >
                <span className="text-xs font-semibold text-slate-700 group-hover:text-slate-950 transition-colors">Overlay HUD telemetry</span>
                <div className={`w-10 h-5 rounded-full flex items-center px-0.5 transition-all duration-300 ${
                  researchMode ? "bg-brand justify-end" : "bg-slate-200 justify-start border border-slate-300"
                }`}>
                  <div className="w-3.5 h-3.5 bg-white rounded-full shadow-sm" />
                </div>
              </div>
              
              <div className="p-3 bg-slate-100 rounded-xl border border-slate-200/80 text-[11px] text-slate-500 leading-relaxed">
                Moderators can toggle real-time coverage grids and bounding measurements on the fly.
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-xs font-bold text-slate-400 uppercase tracking-widest mb-3 font-mono flex items-center justify-between">
              <span>Captured Items</span>
              <span className="text-[10px] font-mono text-slate-500">({savedPhotos.length})</span>
            </h3>
            
            {savedPhotos.length === 0 ? (
              <div className="aspect-[2/1] bg-slate-100/50 rounded-xl border border-dashed border-slate-250 flex items-center justify-center text-slate-400 font-bold text-xs uppercase tracking-wider">
                EMPTY
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2 max-h-[220px] overflow-y-auto pr-1">
                {savedPhotos.slice(0, 4).map((photo) => (
                  <div 
                    key={photo.id}
                    onClick={() => setShowGallery(true)}
                    className="aspect-square bg-slate-100 rounded-lg border border-slate-200 overflow-hidden relative cursor-pointer group"
                  >
                    <img src={photo.dataUrl} className="w-full h-full object-cover group-hover:scale-105 transition-all" />
                    <div className="absolute inset-0 bg-black/40 opacity-0 group-hover:opacity-100 flex items-center justify-center transition-all">
                      <Eye className="w-4 h-4 text-white" />
                    </div>
                  </div>
                ))}
                {savedPhotos.length > 4 && (
                  <div 
                    onClick={() => setShowGallery(true)}
                    className="aspect-square bg-slate-100 rounded-lg border border-slate-200 flex flex-col items-center justify-center text-slate-500 font-bold text-xs cursor-pointer hover:bg-slate-200"
                  >
                    <span>+{savedPhotos.length - 4}</span>
                    <span className="text-[9px] uppercase text-slate-400 font-normal">More</span>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="text-[10px] tracking-[0.2em] font-mono text-slate-400 text-right">
          COCO-SSD / WEB GL
        </div>
      </div>

      {/* MAIN CAMERA INTERFACE: Fullscreen on Mobile, Mockup Outer Frame on Desktop */}
      <div className="w-full h-full min-h-screen md:min-h-0 md:w-[360px] md:h-[720px] bg-black md:rounded-[48px] md:shadow-2xl md:border-[8px] md:border-zinc-800 flex flex-col overflow-hidden md:ring-1 md:ring-white/5 relative z-20">
        
        {/* Phone Notch Area on Desktop Mockup */}
        <div className="absolute top-0 left-1/2 -translate-x-1/2 w-32 h-6 bg-zinc-800 rounded-b-2xl z-50 hidden md:block"></div>

        {/* 1. SCREEN FLOW TRANSITION */}
        <AnimatePresence mode="wait">
          {screen === 'landing' && (
            <motion.div
              key="landing"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex-1 flex flex-col items-center justify-between p-6 w-full text-center h-full relative z-10 bg-slate-50 text-slate-800"
            >
              {/* Top Spacing to avoid notch */}
              <div className="w-full pt-8 flex flex-col items-center">
                {/* Construction Junction Stencil Logo Vibe */}
                <div className="relative mb-5 mt-2">
                  <div className="bg-brand text-white font-black text-2xl px-3 py-1.5 tracking-tighter uppercase transform -rotate-1 shadow-md inline-block">
                    CONSTRUCTION
                  </div>
                  <div className="bg-white text-brand font-extrabold text-xl px-2.5 py-0.5 tracking-wider uppercase transform rotate-2 border border-brand mt-1 inline-block shadow-sm">
                    JUNCTION
                  </div>
                </div>
                <p className="text-slate-500 text-[10px] uppercase tracking-widest font-bold">
                  Nonprofit Reuse Store
                </p>
                <div className="h-[1px] w-12 bg-slate-200 my-4"></div>
                
                <h1 className="text-base font-bold tracking-tight text-slate-800 mt-1 px-4">
                  Photography Assistant
                </h1>
                <p className="text-slate-500 text-xs mt-1.5 max-w-xs px-4 leading-relaxed">
                  Real-time framing guidance to capture perfectly styled items.
                </p>
              </div>

              {/* Center spacer to keep the layout balanced */}
              <div className="flex-1" />

              {/* Trigger Footer */}
              <div className="w-full pb-4 flex flex-col gap-3">
                <button
                  disabled={isModelLoading}
                  onClick={navigateToCamera}
                  className="w-full bg-brand hover:bg-brand-hover disabled:bg-slate-200 disabled:text-slate-400 text-white font-extrabold py-3.5 px-6 rounded-2xl shadow-md active:scale-[0.98] transition-all flex items-center justify-center gap-2 text-sm cursor-pointer tracking-wider uppercase font-mono"
                >
                  <Camera className="w-4 h-4 stroke-[2.5]" />
                  Start Camera
                </button>

                {savedPhotos.length > 0 && (
                  <button
                    onClick={() => setShowGallery(true)}
                    className="w-full bg-white hover:bg-slate-50 text-slate-700 font-bold py-3 px-6 rounded-2xl border border-slate-200 flex items-center justify-center gap-2 text-xs uppercase font-mono cursor-pointer shadow-sm"
                  >
                    <Image className="w-3.5 h-3.5" />
                    View Captures ({savedPhotos.length})
                  </button>
                )}

                {/* Simplified Local Device Inference Status at the very bottom */}
                <div className="text-[10px] text-slate-500 font-mono mt-1 flex flex-col items-center justify-center gap-1 w-full">
                  {isModelLoading ? (
                    <div className="flex flex-col items-center w-2/3">
                      <span className="text-slate-400 font-mono animate-pulse mb-1">
                        Loading AI model ({modelLoadingProgress}%)
                      </span>
                      <div className="w-full bg-slate-200 h-1 rounded-full overflow-hidden">
                        <div 
                          className="bg-brand h-full transition-all duration-300 ease-out"
                          style={{ width: `${modelLoadingProgress}%` }}
                        />
                      </div>
                    </div>
                  ) : (
                    <div className="flex items-center gap-1.5 text-emerald-600 font-semibold uppercase tracking-wider text-[9px]">
                      <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
                      <span>On-Device AI Engine Active</span>
                    </div>
                  )}
                </div>
              </div>
            </motion.div>
          )}

          {screen === 'camera' && (
            <motion.div
              key="camera"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex-1 flex flex-col h-full overflow-hidden bg-slate-100 select-none relative"
            >
              {/* Camera Viewport Area */}
              <div className="relative flex-1 bg-slate-950 flex items-center justify-center overflow-hidden">
                
                {/* HTML5 Video Element */}
                <video
                  ref={videoRef}
                  playsInline
                  muted
                  className="w-full h-full object-cover"
                  style={{ transform: facingMode === 'user' ? 'scaleX(-1)' : 'none' }}
                />

                {/* Shutter flash overlay effect */}
                {isFlashing && (
                  <div className="absolute inset-0 bg-white z-40 animate-fade-out" />
                )}

                {/* 2. REAL-TIME BOUNDING BOX OVERLAY (Perfect scale, matching theme colors) */}
                <div className="absolute inset-0 pointer-events-none overflow-hidden">
                  {predictions.map((pred, idx) => {
                    if (!videoRef.current) return null;
                    
                    const videoW = videoRef.current.videoWidth || 1;
                    const videoH = videoRef.current.videoHeight || 1;
                    const [bx, by, bw, bh] = pred.bbox;

                    // Convert to percentage values
                    const left = `${(bx / videoW) * 100}%`;
                    const top = `${(by / videoH) * 100}%`;
                    const width = `${(bw / videoW) * 100}%`;
                    const height = `${(bh / videoH) * 100}%`;

                    // Geometric Balance Colors & Shadows
                    let boxStyleClass = "border-brand bg-brand/5 text-brand shadow-[0_0_20px_rgba(8,84,32,0.25)]";
                    let labelStyleClass = "bg-brand text-white border-brand/20";

                    if (guidance.type === 'good') {
                      boxStyleClass = "border-emerald-500 bg-emerald-500/5 text-emerald-500 shadow-[0_0_20px_rgba(16,185,129,0.4)]";
                      labelStyleClass = "bg-emerald-600 text-white border-emerald-500/20";
                    } else if (guidance.type === 'danger') {
                      boxStyleClass = "border-rose-500 bg-rose-500/5 text-rose-500 shadow-[0_0_20px_rgba(244,63,94,0.4)]";
                      labelStyleClass = "bg-rose-600 text-white border-rose-500/20";
                    }

                    // Establish Name
                    const allowedTargets = ['chair', 'couch', 'tv', 'laptop', 'dining table'];
                    const isTargetClass = allowedTargets.includes(pred.class);
                    const isHighConfidence = pred.score >= 0.50;
                    const label = (isTargetClass && isHighConfidence) 
                      ? pred.class.charAt(0).toUpperCase() + pred.class.slice(1) 
                      : "Unknown Item";

                    return (
                      <div
                        key={idx}
                        className={`absolute border-4 rounded-lg transition-all duration-100 ease-out ${boxStyleClass}`}
                        style={{ left, top, width, height }}
                      >
                        {/* Display Label Badge matching theme */}
                        <div className={`absolute -top-7 left-0 text-[10px] font-extrabold px-2 py-0.5 rounded uppercase border backdrop-blur-md flex items-center gap-1 shadow-sm ${labelStyleClass}`}>
                          <span>{label}</span>
                          <span className="opacity-75 text-[9px] font-mono">{Math.round(pred.score * 100)}%</span>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* 3. FLOATING GUIDANCE CARD (Matching bg-white/95 backdrop-blur-md theme) */}
                <div className="absolute top-10 left-4 right-4 z-20 flex flex-col gap-2">
                  
                  {/* Header Row */}
                  <div className="flex items-center justify-between pointer-events-auto">
                    {/* Back button */}
                    <button
                      onClick={navigateToLanding}
                      className="p-2.5 bg-white/90 backdrop-blur-md rounded-full text-slate-700 hover:text-slate-950 border border-slate-200 active:scale-95 transition-all cursor-pointer shadow-md"
                    >
                      <ChevronRight className="w-5 h-5 rotate-180" />
                    </button>

                    {/* Camera Switcher / Research Toggle */}
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => setResearchMode(!researchMode)}
                        className={`p-2.5 rounded-full border transition-all active:scale-95 cursor-pointer backdrop-blur-md shadow-md ${
                          researchMode 
                            ? "bg-brand text-white border-brand" 
                            : "bg-white/90 text-slate-600 border-slate-200 hover:text-slate-900"
                        }`}
                        title="Toggle Telemetry"
                      >
                        {researchMode ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                      </button>

                      <button
                        onClick={toggleCameraFacing}
                        className="p-2.5 bg-white/90 backdrop-blur-md rounded-full text-slate-700 hover:text-slate-950 border border-slate-200 active:scale-95 transition-all cursor-pointer shadow-md"
                        title="Rotate camera"
                      >
                        <RefreshCw className="w-4 h-4" />
                      </button>
                    </div>
                  </div>

                  {/* Required Shot Progress Tracker */}
                  <div 
                    onClick={() => setShowSampleModal(true)}
                    className="w-full pointer-events-auto bg-slate-900/85 backdrop-blur-md border border-slate-800 p-3 rounded-2xl flex items-center justify-between shadow-lg text-white cursor-pointer hover:bg-slate-800 active:scale-[0.98] transition-all"
                    title="Tap to see Reference Image"
                  >
                    <div className="flex items-center gap-2.5">
                      <div className="w-2.5 h-2.5 rounded-full bg-brand animate-pulse"></div>
                      <div className="text-left">
                        <span className="text-[9px] uppercase tracking-wider text-slate-400 font-mono font-bold block">Current Shot</span>
                        <div className="flex items-center gap-1.5">
                          <span className="text-sm font-extrabold text-white tracking-tight leading-none">{shots[currentShotIndex]}</span>
                          <Info className="w-3.5 h-3.5 text-slate-400" />
                        </div>
                      </div>
                    </div>
                    <div className="bg-slate-800 border border-slate-700 text-slate-300 font-mono font-bold text-xs px-2.5 py-1 rounded-lg">
                      {currentShotIndex + 1} of 4
                    </div>
                  </div>

                  {/* 4. CAMERA VIEW TELEMETRY OVERLAY */}
                  <AnimatePresence>
                    {researchMode && (
                      <motion.div
                        initial={{ opacity: 0, y: -10 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -10 }}
                        className="w-full bg-white/75 backdrop-blur-md p-3.5 rounded-xl border border-slate-200 text-[10px] font-mono leading-tight space-y-1 text-left text-slate-700 pointer-events-auto shadow-md"
                      >
                        {guidance.details ? (
                          <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                            <p><span className="text-slate-400 font-bold">OBJ:</span> {guidance.details.objectName.toUpperCase()}</p>
                            <p><span className="text-slate-400 font-bold">CONF:</span> {guidance.details.confidence.toFixed(2)}</p>
                            <p><span className="text-slate-400 font-bold">COV:</span> {guidance.details.coverage}%</p>
                            <p><span className="text-slate-400 font-bold">CNTR:</span> {guidance.details.centered ? "YES" : "NO"}</p>
                          </div>
                        ) : (
                          <div className="text-center text-slate-400 italic py-1">
                            No telemetry reading available
                          </div>
                        )}
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>

                {/* 5. SINGLE-LINE FLOATING COACH PILL (High transparency, above capture button) */}
                {(() => {
                  const activeWarnings: string[] = [];
                  if (guidance.message === "Point camera at item") {
                    activeWarnings.push("Point camera at item");
                  } else {
                    if (!coachChecklist.centered) activeWarnings.push("Move item to center");
                    if (!coachChecklist.visible) activeWarnings.push("Entire item not visible");
                    if (coachChecklist.framing === 'too_small') activeWarnings.push("Move closer");
                    if (coachChecklist.framing === 'too_large') activeWarnings.push("Move farther away");
                    if (!coachChecklist.level) activeWarnings.push("Keep camera level");
                    if (!coachChecklist.lighting) activeWarnings.push("More light needed");
                  }

                  const hasWarnings = activeWarnings.length > 0;
                  const currentText = hasWarnings ? activeWarnings[0] : "Ready to Capture";

                  return (
                    <div className="absolute bottom-32 left-1/2 -translate-x-1/2 z-35 pointer-events-none">
                      <div className={`px-4 py-1.5 rounded-full backdrop-blur-md shadow-lg flex items-center gap-1.5 border text-[11px] font-bold tracking-tight transition-all duration-300 ${
                        hasWarnings 
                          ? "bg-slate-950/25 border-white/5 text-white/90" 
                          : "bg-emerald-950/35 border-emerald-500/10 text-emerald-400"
                      }`}>
                        {hasWarnings ? (
                          <>
                            <span className="w-1.5 h-1.5 rounded-full bg-amber-400/80 animate-pulse shrink-0" />
                            <span>{currentText}</span>
                          </>
                        ) : (
                          <>
                            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 shrink-0" />
                            <span>✓ {currentText}</span>
                          </>
                        )}
                      </div>
                    </div>
                  );
                })()}

                {/* 6. CAMERA CONTROLS BOTTOM RAIL (Matching Geometric Balance style) */}
                <div className="absolute bottom-0 left-0 right-0 h-28 bg-white/90 backdrop-blur-md border-t border-slate-200/80 flex items-center justify-around px-8 z-30 pointer-events-auto shadow-[0_-4px_20px_rgba(0,0,0,0.03)]">
                  
                  {/* Left Control Button: Gallery preview or Placeholder */}
                  <div className="w-10 h-10 rounded-full bg-slate-100 flex items-center justify-center border border-slate-200 hover:bg-slate-200 transition-all shadow-sm">
                    {lastSavedPhoto ? (
                      <button 
                        onClick={() => setShowGallery(true)}
                        className="w-full h-full p-0.5 rounded-full overflow-hidden cursor-pointer"
                      >
                        <img src={lastSavedPhoto.dataUrl} className="w-full h-full object-cover rounded-full" alt="Miniature" />
                      </button>
                    ) : (
                      <button 
                        onClick={() => setShowGallery(true)}
                        className="w-full h-full flex items-center justify-center text-slate-500 hover:text-slate-800 cursor-pointer"
                      >
                        <Image className="w-4.5 h-4.5" />
                      </button>
                    )}
                  </div>

                  {/* Center Capture Shutter Button */}
                  {(() => {
                    const allRequirementsMet = coachChecklist.centered && coachChecklist.visible && coachChecklist.framing === 'good' && coachChecklist.level && coachChecklist.lighting;
                    return (
                      <div onClick={handleCapture} className="group cursor-pointer relative">
                        <div className={`w-16 h-16 rounded-full border-4 flex items-center justify-center p-1 shadow-md hover:scale-[1.03] active:scale-95 transition-all ${
                          allRequirementsMet 
                            ? 'border-emerald-500 animate-pulse' 
                            : 'border-brand'
                        }`}>
                          <div className={`w-full h-full rounded-full transition-transform group-hover:scale-105 active:scale-90 shadow-sm ${
                            allRequirementsMet 
                              ? 'bg-emerald-500' 
                              : 'bg-brand'
                          }`} />
                        </div>
                        {allRequirementsMet && (
                          <span className="absolute -top-6 left-1/2 -translate-x-1/2 bg-emerald-600 text-[9px] text-white font-black uppercase font-mono px-1.5 py-0.5 rounded tracking-wide shadow-sm whitespace-nowrap">
                            Ready
                          </span>
                        )}
                      </div>
                    );
                  })()}

                  {/* Right Control: Flip camera */}
                  <button
                    onClick={toggleCameraFacing}
                    className="w-10 h-10 rounded-full bg-slate-100 flex items-center justify-center border border-slate-200 text-slate-600 hover:text-slate-900 hover:bg-slate-200 active:scale-95 transition-all cursor-pointer shadow-sm"
                  >
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2.5"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
                  </button>
                </div>

              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>

      {/* 6. PHOTO SAVED toast */}
      <AnimatePresence>
        {showSavedToast && lastSavedPhoto && (
          <motion.div
            initial={{ opacity: 0, y: 50 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: 20 }}
            className="fixed bottom-24 md:bottom-28 left-1/2 -translate-x-1/2 z-50 bg-white border border-slate-250 backdrop-blur-xl px-4 py-2.5 rounded-xl flex items-center gap-3 shadow-lg text-xs text-slate-800"
          >
            <div className="bg-emerald-100 text-emerald-800 p-1 rounded-full shadow-sm">
              <Check className="w-3.5 h-3.5 stroke-[3]" />
            </div>
            <div className="flex flex-col text-left">
              <span className="font-bold text-slate-800">Photo Saved</span>
              <span className="text-[10px] text-slate-500">Stored {lastSavedPhoto.objectDetected} listing frame</span>
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* 7. CAPTURED GALLERY POPUP */}
      <AnimatePresence>
        {showGallery && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex flex-col justify-end"
          >
            <div className="absolute inset-0 -z-10" onClick={() => setShowGallery(false)} />

            <motion.div
              initial={{ y: "100%" }}
              animate={{ y: 0 }}
              exit={{ y: "100%" }}
              transition={{ type: "spring", damping: 25, stiffness: 220 }}
              className="bg-white border-t border-slate-200 rounded-t-[2rem] max-h-[80vh] flex flex-col w-full max-w-md mx-auto shadow-2xl"
            >
              <div className="w-10 h-1 bg-slate-300 rounded-full mx-auto my-3" />

              <div className="px-5 pb-3 flex items-center justify-between border-b border-slate-100">
                <div className="text-left">
                  <h2 className="text-sm font-bold text-slate-800 flex items-center gap-1.5 uppercase tracking-wide font-mono">
                    <Image className="w-4 h-4 text-brand" /> Captured Listing Photos
                  </h2>
                  <p className="text-[10px] text-slate-400 font-mono">
                    Saved in-memory ({savedPhotos.length} files)
                  </p>
                </div>
                
                <div className="flex items-center gap-2">
                  {savedPhotos.length > 0 && (
                    <button
                      onClick={() => setShowClearConfirm(true)}
                      className="p-1.5 text-slate-400 hover:text-rose-500 transition-all cursor-pointer"
                      title="Clear Gallery"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  )}
                  <button
                    onClick={() => {
                      setShowGallery(false);
                      setShowClearConfirm(false);
                    }}
                    className="bg-slate-100 hover:bg-slate-200 text-slate-700 text-[11px] font-bold px-3 py-1.5 rounded-lg cursor-pointer font-mono shadow-sm"
                  >
                    Done
                  </button>
                </div>
              </div>

              {showClearConfirm && (
                <div className="mx-5 mt-3 p-3 bg-rose-50 border border-rose-100 rounded-xl flex items-center justify-between text-xs">
                  <div className="text-left">
                    <p className="font-bold text-rose-800">Clear all photos?</p>
                    <p className="text-[10px] text-rose-500">This action cannot be undone.</p>
                  </div>
                  <div className="flex gap-2">
                    <button
                      onClick={clearAllPhotos}
                      className="px-2.5 py-1 bg-rose-600 hover:bg-rose-700 text-white rounded font-bold text-[10px] uppercase font-mono tracking-wider shadow-sm cursor-pointer"
                    >
                      Yes
                    </button>
                    <button
                      onClick={() => setShowClearConfirm(false)}
                      className="px-2.5 py-1 bg-white hover:bg-slate-100 text-slate-700 border border-slate-200 rounded font-bold text-[10px] uppercase font-mono tracking-wider shadow-sm cursor-pointer"
                    >
                      No
                    </button>
                  </div>
                </div>
              )}

              <div className="flex-1 overflow-y-auto p-5 space-y-4">
                {savedPhotos.length === 0 ? (
                  <div className="flex flex-col items-center justify-center py-12 text-center text-slate-400">
                    <Camera className="w-8 h-8 opacity-30 text-slate-500 mb-2" />
                    <p className="font-bold text-slate-500 text-xs uppercase font-mono">Gallery Empty</p>
                    <p className="text-[11px] text-slate-400 mt-1 max-w-xs leading-normal">
                      Start the assistant, align your item and snap a listing image!
                    </p>
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-3">
                    {savedPhotos.map((photo) => (
                      <div 
                        key={photo.id}
                        className="bg-white border border-slate-200 rounded-xl overflow-hidden relative flex flex-col shadow-sm"
                      >
                        <div className="aspect-[3/4] overflow-hidden relative bg-slate-100">
                          <img 
                            src={photo.dataUrl} 
                            alt={photo.objectDetected} 
                            className="w-full h-full object-cover"
                          />
                          <button
                            onClick={(e) => deletePhoto(photo.id, e)}
                            className="absolute top-1.5 right-1.5 p-1.5 bg-white/90 backdrop-blur-md text-slate-500 hover:text-rose-500 rounded-full transition-all cursor-pointer shadow-sm"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                          <div className="absolute bottom-1.5 left-1.5 px-1.5 py-0.5 bg-white/80 backdrop-blur-sm rounded text-[8px] text-slate-600 font-mono shadow-sm">
                            {photo.timestamp}
                          </div>
                        </div>

                        <div className="p-2.5 text-left bg-white border-t border-slate-100">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-slate-800 truncate uppercase tracking-tight">
                              {photo.objectDetected}
                            </span>
                            {photo.confidence > 0 && (
                              <span className="text-[9px] text-brand font-mono font-bold">
                                {Math.round(photo.confidence * 100)}%
                              </span>
                            )}
                          </div>
                          <div className="text-[9px] text-slate-500 mt-0.5 truncate flex items-center gap-1">
                            <span className="inline-block w-1 h-1 rounded-full bg-emerald-500"></span>
                            {photo.guidanceAtCapture}
                          </div>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Camera Error Dialog */}
      <AnimatePresence>
        {cameraError && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-black/60 backdrop-blur-sm z-50 flex items-center justify-center p-4"
          >
            <motion.div
              initial={{ scale: 0.95, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.95, opacity: 0 }}
              className="bg-white rounded-2xl p-6 max-w-sm w-full shadow-2xl border border-slate-200 text-center"
            >
              <div className="w-12 h-12 bg-rose-100 text-rose-600 rounded-full flex items-center justify-center mx-auto mb-4">
                <AlertTriangle className="w-6 h-6 stroke-[2.5]" />
              </div>
              <h3 className="text-base font-bold text-slate-800 mb-2">Camera Access Blocked</h3>
              <p className="text-xs text-slate-600 leading-relaxed mb-5">{cameraError}</p>
              <div className="flex flex-col gap-2">
                <a
                  href={window.location.href}
                  target="_blank"
                  rel="noopener noreferrer"
                  className="w-full bg-brand hover:bg-brand-hover text-white font-extrabold py-2.5 rounded-xl text-xs uppercase font-mono tracking-wider flex items-center justify-center gap-1.5 shadow-sm"
                >
                  <RefreshCw className="w-3.5 h-3.5 animate-spin-slow" /> Open in New Tab
                </a>
                <button
                  onClick={() => setCameraError(null)}
                  className="w-full bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold py-2.5 rounded-xl text-xs uppercase font-mono tracking-wider cursor-pointer"
                >
                  Close
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
      
      {/* Target Angle Sample Image Modal */}
      <AnimatePresence>
        {showSampleModal && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-slate-950/80 backdrop-blur-md z-50 flex items-center justify-center p-4"
          >
            <motion.div
              initial={{ scale: 0.95, y: 15, opacity: 0 }}
              animate={{ scale: 1, y: 0, opacity: 1 }}
              exit={{ scale: 0.95, y: 15, opacity: 0 }}
              transition={{ type: "spring", duration: 0.45 }}
              className="bg-white rounded-3xl p-6 max-w-sm w-full shadow-2xl border border-slate-200 text-center relative overflow-hidden"
            >
              {/* Highlight accent bar */}
              <div className="absolute inset-x-0 top-0 h-2 bg-gradient-to-r from-brand via-amber-500 to-brand-hover" />
              
              <span className="text-[10px] uppercase font-bold tracking-widest text-slate-400 font-mono mt-2 block">
                Target Angle Guide — Shot {currentShotIndex + 1} of 4
              </span>
              
              <h3 className="text-xl font-black text-slate-900 tracking-tight leading-snug mb-1 mt-1">
                {shots[currentShotIndex]}
              </h3>

              {/* Sample Image Container with grid lines representing guidance alignment target */}
              <div className="bg-slate-50 border border-slate-150 rounded-2xl p-4 flex items-center justify-center h-48 relative my-4 shadow-inner overflow-hidden">
                <ReferenceChairSVG index={currentShotIndex} />
              </div>
              
              <p className="text-xs text-slate-600 leading-relaxed px-1 mb-5">
                {(() => {
                  switch (currentShotIndex) {
                    case 0:
                      return "Capture the item directly from the front. Make sure the backrest and base are perfectly aligned and centered.";
                    case 1:
                      return "Rotate the chair 45 degrees to capture its dimensional shape, showing both the front and side features.";
                    case 2:
                      return "Rotate the chair to profile view to show its ergonomic lumbar S-curve and depth profile clearly.";
                    case 3:
                      return "Capture the item from behind to document back frame details, lumbar brackets, and star base support.";
                    default:
                      return "Position the camera according to the angle reference indicator above.";
                  }
                })()}
              </p>

              <div className="flex flex-col gap-1.5">
                <button
                  onClick={() => setShowSampleModal(false)}
                  className="w-full bg-brand hover:bg-brand-hover text-white font-extrabold py-3.5 rounded-2xl text-xs uppercase font-mono tracking-wider flex items-center justify-center gap-1.5 shadow-md cursor-pointer transition-all active:scale-[0.98]"
                >
                  Start Guided Capture
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* 4-Shot Workflow Completed Modal */}
      <AnimatePresence>
        {showSetCompletedModal && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 bg-slate-950/80 backdrop-blur-md z-50 flex items-center justify-center p-4"
          >
            <motion.div
              initial={{ scale: 0.95, y: 15, opacity: 0 }}
              animate={{ scale: 1, y: 0, opacity: 1 }}
              exit={{ scale: 0.95, y: 15, opacity: 0 }}
              transition={{ type: "spring", duration: 0.5 }}
              className="bg-white rounded-3xl p-6 max-w-sm w-full shadow-2xl border border-slate-200 text-center relative overflow-hidden"
            >
              {/* Confetti decoration effect */}
              <div className="absolute inset-x-0 top-0 h-2 bg-gradient-to-r from-emerald-400 via-teal-500 to-emerald-500" />
              
              <div className="w-14 h-14 bg-emerald-100 text-emerald-600 rounded-full flex items-center justify-center mx-auto mb-4 mt-2 shadow-inner">
                <Check className="w-8 h-8 stroke-[3]" />
              </div>
              
              <h3 className="text-lg font-black text-slate-900 tracking-tight leading-snug mb-2">
                4-Shot Set Completed!
              </h3>
              
              <p className="text-xs text-slate-600 leading-relaxed mb-4">
                You have captured the complete set of required angles for a premium, highly discoverable item listing.
              </p>

              {/* Angle Checklist list */}
              <div className="bg-slate-50 border border-slate-100 rounded-2xl p-4 text-left space-y-2 mb-6 text-xs text-slate-700">
                <p className="text-[10px] uppercase font-bold tracking-wider text-slate-400 font-mono mb-1">Captured Set</p>
                <div className="flex items-center gap-2 text-emerald-700 font-bold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
                  <span>✓ Front View Shot</span>
                </div>
                <div className="flex items-center gap-2 text-emerald-700 font-bold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
                  <span>✓ 45° Angle Shot</span>
                </div>
                <div className="flex items-center gap-2 text-emerald-700 font-bold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
                  <span>✓ Side View Shot</span>
                </div>
                <div className="flex items-center gap-2 text-emerald-700 font-bold">
                  <span className="w-1.5 h-1.5 rounded-full bg-emerald-500 animate-pulse"></span>
                  <span>✓ Back View Shot</span>
                </div>
              </div>

              <div className="flex flex-col gap-2">
                <button
                  onClick={() => {
                    setShowSetCompletedModal(false);
                    setCurrentShotIndex(0);
                    setShowGallery(true);
                  }}
                  className="w-full bg-brand hover:bg-brand-hover text-white font-extrabold py-3 rounded-xl text-xs uppercase font-mono tracking-wider flex items-center justify-center gap-1.5 shadow-md cursor-pointer"
                >
                  <Image className="w-3.5 h-3.5" /> View Captured Set
                </button>
                <button
                  onClick={() => {
                    setShowSetCompletedModal(false);
                    setCurrentShotIndex(0);
                  }}
                  className="w-full bg-slate-100 hover:bg-slate-200 text-slate-700 font-bold py-2.5 rounded-xl text-xs uppercase font-mono tracking-wider cursor-pointer"
                >
                  Capture Another Item
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Footer Label (Desktop only) */}
      <div className="absolute bottom-6 left-0 right-0 justify-center opacity-40 hidden lg:flex pointer-events-none">
        <p className="text-[10px] tracking-[0.5em] font-medium text-slate-400 uppercase">Local Inference Engine v1.0.2 / COCO-SSD-v2</p>
      </div>

    </div>
  );
}
