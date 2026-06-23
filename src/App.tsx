import React, { useState, useEffect, useRef } from 'react';
import { Camera, RefreshCw, Layers, Shield, Image, Sparkles, AlertTriangle, CheckCircle2, ChevronRight, Check, Trash2, Eye, EyeOff, Info } from 'lucide-react';
import { motion, AnimatePresence } from 'motion/react';
import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import { DetectedObject, GuidanceState, SavedPhoto } from './types';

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
  
  // Research Mode state
  const [researchMode, setResearchMode] = useState(false);
  
  // Captured photos state (stored in memory)
  const [savedPhotos, setSavedPhotos] = useState<SavedPhoto[]>([]);
  const [showSavedToast, setShowSavedToast] = useState(false);
  const [lastSavedPhoto, setLastSavedPhoto] = useState<SavedPhoto | null>(null);
  const [showGallery, setShowGallery] = useState(false);
  
  // Camera Shutter Flash effect
  const [isFlashing, setIsFlashing] = useState(false);

  const videoRef = useRef<HTMLVideoElement>(null);
  const modelRef = useRef<cocoSsd.ObjectDetection | null>(null);
  const detectionIntervalRef = useRef<NodeJS.Timeout | null>(null);

  // 1. Initialize TensorFlow.js and COCO-SSD on mount
  useEffect(() => {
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
  }, []);

  // 2. Manage the Camera Stream
  const startCamera = async (currentFacingMode = facingMode) => {
    // If there is an existing stream, stop it first
    stopCamera();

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
      alert("Could not access your camera. Please ensure camera permissions are enabled in your settings.");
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
    if (preds.length === 0 || videoW === 0 || videoH === 0) {
      setGuidance({
        message: "Point camera at a donation item",
        type: "info",
        priority: 5,
        details: null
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

    // Calculate individual rules
    // Rule 1: Occupies more than 80% height -> Move farther away
    // Rule 2: Occupies less than 35% height -> Move closer
    // Rule 3: Bounding box touches any screen edge -> Entire object not visible
    // Rule 4: Near frame center -> Object centered
    // Rule 5: Roughly 45-75% and centered -> Good framing

    let message = "";
    let type: 'good' | 'warning' | 'danger' | 'info' = 'info';
    let priority = 5;

    if (touchesEdge) {
      message = "⚠ Entire object is not visible";
      type = "danger";
      priority = 1;
    } else if (relativeHeight > 0.80) {
      message = "⚠ Move farther away";
      type = "warning";
      priority = 2;
    } else if (relativeHeight < 0.35) {
      message = "⚠ Move closer";
      type = "warning";
      priority = 3;
    } else if (relativeHeight >= 0.45 && relativeHeight <= 0.75 && isCentered) {
      message = "✅ Good framing";
      type = "good";
      priority = 4;
    } else if (isCentered) {
      message = "✅ Object centered";
      type = "good";
      priority = 4.5;
    } else {
      message = "⚠ Center the object";
      type = "warning";
      priority = 4.8;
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
      
      const newPhoto: SavedPhoto = {
        id: Math.random().toString(36).substring(2, 9),
        timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' }),
        dataUrl,
        objectDetected: guidance.details?.objectName || "Unknown Item",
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
    if (window.confirm("Delete all captured photos from memory?")) {
      setSavedPhotos([]);
      setLastSavedPhoto(null);
      localStorage.removeItem('cj_prototype_photos');
    }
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
    <div className="relative min-h-screen w-full bg-[#0F0F0F] text-white font-sans flex items-center justify-center overflow-hidden">
      
      {/* Background Decorative Blurry Glows */}
      <div className="absolute top-[-10%] left-[-10%] w-[400px] h-[400px] bg-emerald-900/10 rounded-full blur-[120px] pointer-events-none" />
      <div className="absolute bottom-[-10%] right-[-10%] w-[400px] h-[400px] bg-yellow-900/10 rounded-full blur-[120px] pointer-events-none" />

      {/* DESKTOP LEFT SIDEBAR: Brand & Info (Visible on large screens) */}
      <div className="hidden lg:flex absolute left-8 xl:left-12 top-12 bottom-12 w-64 flex-col justify-between pointer-events-none z-10 text-left">
        <div>
          {/* Logo Area */}
          <div className="flex items-center gap-3 mb-8 pointer-events-auto">
            <div className="w-10 h-10 bg-yellow-500 rounded flex items-center justify-center font-black text-black text-xl shadow-md">CJ</div>
            <div className="leading-none">
              <h2 className="font-bold text-xs tracking-widest uppercase text-yellow-500">Construction</h2>
              <h2 className="font-bold text-xs tracking-widest uppercase text-white">Junction</h2>
            </div>
          </div>
          
          {/* Project Details */}
          <div className="space-y-6">
            <div>
              <span className="text-[10px] uppercase tracking-widest text-zinc-500 block mb-1 font-mono">Project</span>
              <p className="text-sm font-semibold text-zinc-200">FrameGuide AI Prototype</p>
            </div>
            <div>
              <span className="text-[10px] uppercase tracking-widest text-zinc-500 block mb-1 font-mono">Session ID</span>
              <p className="text-xs font-mono text-zinc-300 bg-zinc-900/80 border border-zinc-800/60 px-2 py-1 rounded inline-block">
                CJ-TEST-2024-05A
              </p>
            </div>
            <div className="pt-4 border-t border-zinc-800">
              <p className="text-xs leading-relaxed text-zinc-400">
                A real-time guidance system for non-trained employees to capture high-quality product imagery. Runs 100% locally on-device.
              </p>
            </div>
          </div>
        </div>

        <div className="text-[10px] tracking-[0.2em] font-mono text-zinc-600">
          INFERENCE ENGINE V1.0.2
        </div>
      </div>

      {/* DESKTOP RIGHT SIDEBAR: Researcher Controls & Captured Items Gallery */}
      <div className="hidden lg:flex absolute right-8 xl:right-12 top-12 bottom-12 w-64 flex-col justify-between pointer-events-auto z-10 text-left">
        <div className="space-y-8">
          <div>
            <h3 className="text-xs font-bold text-zinc-400 uppercase tracking-widest mb-4 font-mono">Research Controls</h3>
            <div className="space-y-3">
              {/* Overlay Mode Switch */}
              <div 
                onClick={() => setResearchMode(!researchMode)}
                className="flex items-center justify-between p-3 bg-zinc-900/80 rounded-xl border border-zinc-800 cursor-pointer hover:bg-zinc-800/80 transition-all shadow-sm group"
              >
                <span className="text-xs font-semibold text-zinc-300 group-hover:text-white transition-colors">Overlay HUD telemetry</span>
                <div className={`w-10 h-5 rounded-full flex items-center px-0.5 transition-all duration-300 ${
                  researchMode ? "bg-yellow-500 justify-end" : "bg-zinc-850 justify-start border border-zinc-800"
                }`}>
                  <div className="w-3.5 h-3.5 bg-black rounded-full shadow" />
                </div>
              </div>
              
              <div className="p-3 bg-zinc-900/40 rounded-xl border border-zinc-850 text-[11px] text-zinc-400 leading-relaxed">
                Moderators can toggle real-time coverage grids and bounding measurements on the fly.
              </div>
            </div>
          </div>

          <div>
            <h3 className="text-xs font-bold text-zinc-400 uppercase tracking-widest mb-3 font-mono flex items-center justify-between">
              <span>Captured Items</span>
              <span className="text-[10px] font-mono text-zinc-600">({savedPhotos.length})</span>
            </h3>
            
            {savedPhotos.length === 0 ? (
              <div className="aspect-[2/1] bg-zinc-900/40 rounded-xl border border-dashed border-zinc-800 flex items-center justify-center text-zinc-600 font-bold text-xs uppercase tracking-wider">
                EMPTY
              </div>
            ) : (
              <div className="grid grid-cols-2 gap-2 max-h-[220px] overflow-y-auto pr-1">
                {savedPhotos.slice(0, 4).map((photo) => (
                  <div 
                    key={photo.id}
                    onClick={() => setShowGallery(true)}
                    className="aspect-square bg-zinc-800 rounded-lg border border-zinc-750 overflow-hidden relative cursor-pointer group"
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
                    className="aspect-square bg-zinc-900 rounded-lg border border-zinc-800 flex flex-col items-center justify-center text-zinc-400 font-bold text-xs cursor-pointer hover:bg-zinc-850"
                  >
                    <span>+{savedPhotos.length - 4}</span>
                    <span className="text-[9px] uppercase text-zinc-500 font-normal">More</span>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>

        <div className="text-[10px] tracking-[0.2em] font-mono text-zinc-600 text-right">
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
              className="flex-1 flex flex-col items-center justify-between p-6 w-full text-center h-full relative z-10"
            >
              {/* Top Spacing to avoid notch */}
              <div className="w-full pt-8 flex flex-col items-center">
                {/* Construction Junction Stencil Logo Vibe */}
                <div className="relative mb-5 mt-2">
                  <div className="bg-yellow-500 text-black font-black text-2xl px-3 py-1.5 tracking-tighter uppercase transform -rotate-1 shadow-lg inline-block">
                    CONSTRUCTION
                  </div>
                  <div className="bg-zinc-900 text-yellow-500 font-extrabold text-xl px-2.5 py-0.5 tracking-wider uppercase transform rotate-2 border border-yellow-500 mt-1 inline-block shadow-md">
                    JUNCTION
                  </div>
                </div>
                <p className="text-zinc-500 text-[10px] uppercase tracking-widest font-bold">
                  Nonprofit Reuse Store
                </p>
                <div className="h-[1px] w-12 bg-zinc-800 my-4"></div>
                
                <h1 className="text-base font-bold tracking-tight text-white mt-1 px-4">
                  Photography Assistant
                </h1>
                <p className="text-zinc-400 text-xs mt-1.5 max-w-xs px-4 leading-relaxed">
                  Real-time framing guidance prototype for testing. Built to help listing staff capture perfectly styled items.
                </p>
              </div>

              {/* Model Status Board */}
              <div className="w-full bg-zinc-900/40 border border-zinc-800/80 rounded-2xl p-4 flex flex-col items-center shadow-inner">
                <div className="flex items-center gap-1.5 mb-2">
                  <Layers className="w-4 h-4 text-yellow-500" />
                  <span className="text-[10px] font-bold text-zinc-400 uppercase tracking-widest font-mono">
                    Local Device Inference
                  </span>
                </div>
                
                {isModelLoading ? (
                  <div className="w-full flex flex-col items-center">
                    <div className="w-full bg-zinc-850 h-1.5 rounded-full overflow-hidden mb-2">
                      <div 
                        className="bg-yellow-500 h-full transition-all duration-300 ease-out"
                        style={{ width: `${modelLoadingProgress}%` }}
                      />
                    </div>
                    <span className="text-[11px] text-zinc-500 animate-pulse font-mono">
                      Loading model ({modelLoadingProgress}%)
                    </span>
                  </div>
                ) : (
                  <div className="flex flex-col items-center">
                    <div className="flex items-center gap-1.5 text-emerald-400 font-bold text-xs font-mono uppercase tracking-wide">
                      <Check className="w-3.5 h-3.5 bg-emerald-500/15 rounded-full p-0.5" />
                      COCO-SSD Framework Loaded
                    </div>
                    <p className="text-[10px] text-zinc-500 mt-1 text-center">
                      Runs 100% locally with high-speed WebGL fallback. No data leaves your phone.
                    </p>
                  </div>
                )}
              </div>

              {/* Supported items guide */}
              <div className="w-full bg-zinc-950/40 rounded-xl p-3.5 border border-zinc-900 text-left">
                <h3 className="text-[10px] font-extrabold uppercase tracking-widest text-zinc-500 mb-2.5 flex items-center gap-1.5 font-mono">
                  <Sparkles className="w-3 h-3 text-yellow-500" /> Calibration Targets
                </h3>
                <div className="grid grid-cols-2 gap-1.5 text-xs text-zinc-300">
                  <div className="flex items-center gap-1.5 px-2 py-1 bg-zinc-900/60 rounded">
                    <span className="w-1 h-1 rounded-full bg-yellow-500"></span> Chair
                  </div>
                  <div className="flex items-center gap-1.5 px-2 py-1 bg-zinc-900/60 rounded">
                    <span className="w-1 h-1 rounded-full bg-yellow-500"></span> Couch / Sofa
                  </div>
                  <div className="flex items-center gap-1.5 px-2 py-1 bg-zinc-900/60 rounded">
                    <span className="w-1 h-1 rounded-full bg-yellow-500"></span> Table / Desk
                  </div>
                  <div className="flex items-center gap-1.5 px-2 py-1 bg-zinc-900/60 rounded">
                    <span className="w-1 h-1 rounded-full bg-yellow-500"></span> TV / Laptop
                  </div>
                </div>
              </div>

              {/* Trigger Footer */}
              <div className="w-full pb-4 flex flex-col gap-3">
                <button
                  disabled={isModelLoading}
                  onClick={navigateToCamera}
                  className="w-full bg-yellow-500 hover:bg-yellow-600 disabled:bg-zinc-800 disabled:text-zinc-600 text-black font-extrabold py-3.5 px-6 rounded-2xl shadow-xl active:scale-[0.98] transition-all flex items-center justify-center gap-2 text-sm cursor-pointer tracking-wider uppercase font-mono"
                >
                  <Camera className="w-4 h-4 stroke-[2.5]" />
                  Start Camera
                </button>

                {savedPhotos.length > 0 && (
                  <button
                    onClick={() => setShowGallery(true)}
                    className="w-full bg-zinc-900 hover:bg-zinc-800 text-zinc-300 font-bold py-3 px-6 rounded-2xl border border-zinc-800 flex items-center justify-center gap-2 text-xs uppercase font-mono cursor-pointer"
                  >
                    <Image className="w-3.5 h-3.5" />
                    View Captures ({savedPhotos.length})
                  </button>
                )}
              </div>
            </motion.div>
          )}

          {screen === 'camera' && (
            <motion.div
              key="camera"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              className="flex-1 flex flex-col h-full overflow-hidden bg-black select-none relative"
            >
              {/* Camera Viewport Area */}
              <div className="relative flex-1 bg-zinc-950 flex items-center justify-center overflow-hidden">
                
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
                    let boxStyleClass = "border-yellow-500 bg-yellow-500/5 text-yellow-500 shadow-[0_0_20px_rgba(234,179,8,0.25)]";
                    if (guidance.type === 'good') {
                      boxStyleClass = "border-emerald-500 bg-emerald-500/5 text-emerald-500 shadow-[0_0_20px_rgba(16,185,129,0.4)]";
                    } else if (guidance.type === 'danger') {
                      boxStyleClass = "border-rose-500 bg-rose-500/5 text-rose-500 shadow-[0_0_20px_rgba(244,63,94,0.4)]";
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
                        <div className="absolute -top-7 left-0 bg-black text-white text-[10px] font-extrabold px-2 py-0.5 rounded uppercase border border-zinc-800 backdrop-blur-md flex items-center gap-1 shadow-md">
                          <span>{label}</span>
                          <span className="opacity-60 text-[9px] font-mono">{Math.round(pred.score * 100)}%</span>
                        </div>
                      </div>
                    );
                  })}
                </div>

                {/* 3. FLOATING GUIDANCE CARD (Matching bg-black/60 backdrop-blur-md border border-white/20 theme) */}
                <div className="absolute top-10 left-4 right-4 z-20 flex flex-col gap-2">
                  
                  {/* Header Row */}
                  <div className="flex items-center justify-between pointer-events-auto">
                    {/* Back button */}
                    <button
                      onClick={navigateToLanding}
                      className="p-2.5 bg-black/70 backdrop-blur-md rounded-full text-zinc-300 hover:text-white border border-zinc-800 active:scale-95 transition-all cursor-pointer"
                    >
                      <ChevronRight className="w-5 h-5 rotate-180" />
                    </button>

                    {/* Camera Switcher / Research Toggle */}
                    <div className="flex items-center gap-2">
                      <button
                        onClick={() => setResearchMode(!researchMode)}
                        className={`p-2.5 rounded-full border transition-all active:scale-95 cursor-pointer backdrop-blur-md ${
                          researchMode 
                            ? "bg-yellow-500 text-black border-yellow-500" 
                            : "bg-black/70 text-zinc-400 border-zinc-800 hover:text-white"
                        }`}
                        title="Toggle Telemetry"
                      >
                        {researchMode ? <Eye className="w-4 h-4" /> : <EyeOff className="w-4 h-4" />}
                      </button>

                      <button
                        onClick={toggleCameraFacing}
                        className="p-2.5 bg-black/70 backdrop-blur-md rounded-full text-zinc-300 hover:text-white border border-zinc-800 active:scale-95 transition-all cursor-pointer"
                        title="Rotate camera"
                      >
                        <RefreshCw className="w-4 h-4" />
                      </button>
                    </div>
                  </div>

                  {/* Dynamic Guidance Board (Geometric Balance style) */}
                  <div className="w-full pointer-events-auto">
                    <div className="bg-black/60 backdrop-blur-md border border-white/20 p-4 rounded-2xl flex items-center gap-4 shadow-xl">
                      {/* Guidance State Status Circle */}
                      <div className={`w-8 h-8 rounded-full flex items-center justify-center shrink-0 ${
                        guidance.type === 'good' 
                          ? 'bg-emerald-500 text-black' 
                          : guidance.type === 'danger'
                          ? 'bg-rose-500 text-white'
                          : 'bg-yellow-500 text-black'
                      }`}>
                        {guidance.type === 'good' ? (
                          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="3" strokeLinecap="round" strokeLinejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>
                        ) : guidance.type === 'danger' ? (
                          <AlertTriangle className="w-4 h-4" />
                        ) : (
                          <Info className="w-4 h-4" />
                        )}
                      </div>

                      <div className="flex-1 text-left">
                        <p className="text-[10px] text-white/60 uppercase font-bold tracking-wider leading-none mb-1 font-mono">Guidance</p>
                        <p className="text-base font-bold text-white tracking-tight">{guidance.message}</p>
                      </div>

                      {guidance.details && (
                        <span className="text-[9px] bg-white/10 px-2 py-0.5 rounded font-mono font-bold uppercase text-white/80 border border-white/5">
                          {guidance.details.objectName}
                        </span>
                      )}
                    </div>
                  </div>

                  {/* 4. CAMERA VIEW TELEMETRY OVERLAY */}
                  <AnimatePresence>
                    {researchMode && (
                      <motion.div
                        initial={{ opacity: 0, y: -10 }}
                        animate={{ opacity: 1, y: 0 }}
                        exit={{ opacity: 0, y: -10 }}
                        className="w-full bg-black/80 backdrop-blur-sm p-3.5 rounded-xl border border-zinc-700 text-[10px] font-mono leading-tight space-y-1 text-left text-zinc-300 pointer-events-auto shadow-lg"
                      >
                        {guidance.details ? (
                          <div className="grid grid-cols-2 gap-x-3 gap-y-1">
                            <p><span className="text-zinc-500">OBJ:</span> {guidance.details.objectName.toUpperCase()}</p>
                            <p><span className="text-zinc-500">CONF:</span> {guidance.details.confidence.toFixed(2)}</p>
                            <p><span className="text-zinc-500">COV:</span> {guidance.details.coverage}%</p>
                            <p><span className="text-zinc-500">CNTR:</span> {guidance.details.centered ? "YES" : "NO"}</p>
                          </div>
                        ) : (
                          <div className="text-center text-zinc-500 italic py-1">
                            No telemetry reading available
                          </div>
                        )}
                      </motion.div>
                    )}
                  </AnimatePresence>
                </div>

                {/* 5. CAMERA CONTROLS BOTTOM RAIL (Matching Geometric Balance style) */}
                <div className="absolute bottom-0 left-0 right-0 h-28 bg-gradient-to-t from-black to-transparent flex items-center justify-around px-8 z-30 pointer-events-auto">
                  
                  {/* Left Control Button: Gallery preview or Placeholder */}
                  <div className="w-10 h-10 rounded-full bg-zinc-800 flex items-center justify-center border border-zinc-700 hover:bg-zinc-750 transition-all">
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
                        className="w-full h-full flex items-center justify-center text-zinc-400 hover:text-white cursor-pointer"
                      >
                        <Image className="w-4.5 h-4.5" />
                      </button>
                    )}
                  </div>

                  {/* Center Capture Shutter Button */}
                  <div onClick={handleCapture} className="group cursor-pointer relative">
                    <div className="w-16 h-16 rounded-full border-4 border-white flex items-center justify-center p-1 shadow-lg shadow-white/10 active:scale-95 transition-all">
                      <div className="w-full h-full bg-white rounded-full transition-transform group-hover:scale-105 active:scale-90" />
                    </div>
                  </div>

                  {/* Right Control: Flip camera */}
                  <button
                    onClick={toggleCameraFacing}
                    className="w-10 h-10 rounded-full bg-zinc-800 flex items-center justify-center border border-zinc-700 text-white hover:bg-zinc-750 active:scale-95 transition-all cursor-pointer"
                  >
                    <svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="white" strokeWidth="2"><path d="M23 4v6h-6"/><path d="M1 20v-6h6"/><path d="M3.51 9a9 9 0 0 1 14.85-3.36L23 10M1 14l4.64 4.36A9 9 0 0 0 20.49 15"/></svg>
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
            className="fixed bottom-24 md:bottom-28 left-1/2 -translate-x-1/2 z-50 bg-zinc-900 border border-emerald-500/50 backdrop-blur-xl px-4 py-2.5 rounded-xl flex items-center gap-3 shadow-xl text-xs"
          >
            <div className="bg-emerald-500 text-black p-1 rounded-full">
              <Check className="w-3.5 h-3.5 stroke-[3]" />
            </div>
            <div className="flex flex-col text-left">
              <span className="font-bold text-white">Photo Saved</span>
              <span className="text-[10px] text-zinc-400">Stored {lastSavedPhoto.objectDetected} listing frame</span>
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
            className="fixed inset-0 bg-black/85 backdrop-blur-sm z-50 flex flex-col justify-end"
          >
            <div className="absolute inset-0 -z-10" onClick={() => setShowGallery(false)} />

            <motion.div
              initial={{ y: "100%" }}
              animate={{ y: 0 }}
              exit={{ y: "100%" }}
              transition={{ type: "spring", damping: 25, stiffness: 220 }}
              className="bg-zinc-900 border-t border-zinc-800 rounded-t-[2rem] max-h-[80vh] flex flex-col w-full max-w-md mx-auto"
            >
              <div className="w-10 h-1 bg-zinc-700/50 rounded-full mx-auto my-3" />

              <div className="px-5 pb-3 flex items-center justify-between border-b border-zinc-800">
                <div className="text-left">
                  <h2 className="text-sm font-bold text-white flex items-center gap-1.5 uppercase tracking-wide font-mono">
                    <Image className="w-4 h-4 text-yellow-500" /> Captured Listing Photos
                  </h2>
                  <p className="text-[10px] text-zinc-500 font-mono">
                    Saved in-memory ({savedPhotos.length} files)
                  </p>
                </div>
                
                <div className="flex items-center gap-2">
                  {savedPhotos.length > 0 && (
                    <button
                      onClick={clearAllPhotos}
                      className="p-1.5 text-zinc-500 hover:text-rose-400 transition-all cursor-pointer"
                      title="Clear Gallery"
                    >
                      <Trash2 className="w-4 h-4" />
                    </button>
                  )}
                  <button
                    onClick={() => setShowGallery(false)}
                    className="bg-zinc-800 hover:bg-zinc-750 text-white text-[11px] font-bold px-3 py-1.5 rounded-lg cursor-pointer font-mono"
                  >
                    Done
                  </button>
                </div>
              </div>

              <div className="flex-1 overflow-y-auto p-5 space-y-4">
                {savedPhotos.length === 0 ? (
                  <div className="flex flex-col items-center justify-center py-12 text-center text-zinc-500">
                    <Camera className="w-8 h-8 opacity-20 text-zinc-400 mb-2" />
                    <p className="font-bold text-zinc-400 text-xs uppercase font-mono">Gallery Empty</p>
                    <p className="text-[11px] text-zinc-500 mt-1 max-w-xs leading-normal">
                      Start the assistant, align your item and snap a listing image!
                    </p>
                  </div>
                ) : (
                  <div className="grid grid-cols-2 gap-3">
                    {savedPhotos.map((photo) => (
                      <div 
                        key={photo.id}
                        className="bg-zinc-950 border border-zinc-850 rounded-xl overflow-hidden relative flex flex-col"
                      >
                        <div className="aspect-[3/4] overflow-hidden relative bg-zinc-900">
                          <img 
                            src={photo.dataUrl} 
                            alt={photo.objectDetected} 
                            className="w-full h-full object-cover"
                          />
                          <button
                            onClick={(e) => deletePhoto(photo.id, e)}
                            className="absolute top-1.5 right-1.5 p-1.5 bg-black/70 backdrop-blur-md text-zinc-400 hover:text-rose-400 rounded-full transition-all cursor-pointer"
                          >
                            <Trash2 className="w-3.5 h-3.5" />
                          </button>
                          <div className="absolute bottom-1.5 left-1.5 px-1.5 py-0.5 bg-black/60 backdrop-blur-sm rounded text-[8px] text-zinc-400 font-mono">
                            {photo.timestamp}
                          </div>
                        </div>

                        <div className="p-2.5 text-left bg-zinc-900">
                          <div className="flex items-center justify-between">
                            <span className="text-xs font-bold text-zinc-200 truncate uppercase tracking-tight">
                              {photo.objectDetected}
                            </span>
                            {photo.confidence > 0 && (
                              <span className="text-[9px] text-yellow-500 font-mono font-bold">
                                {Math.round(photo.confidence * 100)}%
                              </span>
                            )}
                          </div>
                          <div className="text-[9px] text-zinc-500 mt-0.5 truncate flex items-center gap-1">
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

      {/* Footer Label (Desktop only) */}
      <div className="absolute bottom-6 left-0 right-0 justify-center opacity-30 hidden lg:flex pointer-events-none">
        <p className="text-[10px] tracking-[0.5em] font-light uppercase">Local Inference Engine v1.0.2 / COCO-SSD-v2</p>
      </div>

    </div>
  );
}
