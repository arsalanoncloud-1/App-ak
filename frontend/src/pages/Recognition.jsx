import { useEffect, useState, useRef } from "react";
import axios from "axios";
import { Camera, StopCircle, VideoCamera } from "@phosphor-icons/react";
import { Progress } from "@/components/ui/progress";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";
import { drawSkeleton } from "@/utils/skeleton";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function Recognition({ config, refreshConfig }) {
  const [isStreaming, setIsStreaming] = useState(false);
  const [fps, setFps] = useState(0);
  const [currentWord, setCurrentWord] = useState("-");
  const [currentSentence, setCurrentSentence] = useState("-");
  const [confidence, setConfidence] = useState(0);
  const [history, setHistory] = useState([]);
  const [showSkeleton, setShowSkeleton] = useState(true);
  const [isProcessing, setIsProcessing] = useState(false);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const skeletonCanvasRef = useRef(null);
  const streamRef = useRef(null);
  const frameBufferRef = useRef([]);
  const animationFrameRef = useRef(null);
  const lastFrameTimeRef = useRef(0);
  const showSkeletonRef = useRef(showSkeleton);
  const streamingRef = useRef(false);
  const processingRef = useRef(false);

  useEffect(() => {
    showSkeletonRef.current = showSkeleton;
  }, [showSkeleton]);

  useEffect(() => {
    fetchHistory();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  const fetchHistory = async () => {
    try {
      const response = await axios.get(`${API}/history`);
      setHistory(response.data);
    } catch (error) {
      console.error("Error fetching history:", error);
    }
  };

  const startCamera = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 640, height: 480 }
      });
      
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
        streamRef.current = stream;
        streamingRef.current = true;
        setIsStreaming(true);
        processVideoStream();
        toast.success("Camera started");
      }
    } catch (error) {
      console.error("Error starting camera:", error);
      toast.error("Failed to start camera");
    }
  };

  const stopCamera = () => {
    if (streamRef.current) {
      streamRef.current.getTracks().forEach(track => track.stop());
      streamRef.current = null;
    }
    if (animationFrameRef.current) {
      cancelAnimationFrame(animationFrameRef.current);
    }
    streamingRef.current = false;
    setIsStreaming(false);
    frameBufferRef.current = [];
    if (skeletonCanvasRef.current) {
      const ctx = skeletonCanvasRef.current.getContext('2d');
      ctx.clearRect(0, 0, skeletonCanvasRef.current.width, skeletonCanvasRef.current.height);
    }
    toast.info("Camera stopped");
  };

  const processVideoStream = () => {
    const processFrame = async (timestamp) => {
      if (!streamingRef.current || !videoRef.current || !canvasRef.current) return;

      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      
      if (videoRef.current.videoWidth === 0) {
        animationFrameRef.current = requestAnimationFrame(processFrame);
        return;
      }
      
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      ctx.drawImage(videoRef.current, 0, 0);

      if (timestamp - lastFrameTimeRef.current >= 100) {
        const frameData = canvas.toDataURL('image/jpeg', 0.7);
        frameBufferRef.current.push(frameData);

        if (frameBufferRef.current.length >= 30 && !processingRef.current) {
          recognizeSign();
        }

        const currentFps = 1000 / (timestamp - lastFrameTimeRef.current);
        setFps(Math.round(currentFps));
        lastFrameTimeRef.current = timestamp;
      }

      animationFrameRef.current = requestAnimationFrame(processFrame);
    };

    animationFrameRef.current = requestAnimationFrame(processFrame);
  };

  const recognizeSign = async () => {
    if (processingRef.current || frameBufferRef.current.length < 30) return;
    
    processingRef.current = true;
    setIsProcessing(true);
    try {
      const frames = frameBufferRef.current.slice(-30);
      frameBufferRef.current = frameBufferRef.current.slice(-15);
      
      const landmarkResponse = await axios.post(`${API}/landmarks/extract`, {
        frames: frames,
        include_structured: showSkeletonRef.current
      });

      const { landmarks, structured_landmarks } = landmarkResponse.data;

      if (showSkeletonRef.current && structured_landmarks && structured_landmarks.length > 0 && skeletonCanvasRef.current && videoRef.current) {
        const skCanvas = skeletonCanvasRef.current;
        skCanvas.width = videoRef.current.clientWidth;
        skCanvas.height = videoRef.current.clientHeight;
        const skCtx = skCanvas.getContext('2d');
        drawSkeleton(skCtx, structured_landmarks[structured_landmarks.length - 1], skCanvas.width, skCanvas.height);
      }

      const predictionResponse = await axios.post(`${API}/predict`, {
        landmarks: landmarks
      });

      const { predicted_word, confidence: conf } = predictionResponse.data;
      
      setCurrentWord(predicted_word);
      setConfidence(conf * 100);
      
      if (conf > 0.5) {
        setCurrentSentence(prev => {
          const newSentence = prev === "-" ? predicted_word : `${prev} ${predicted_word}`;
          axios.post(`${API}/history`, {
            word: predicted_word,
            sentence: newSentence,
            confidence: conf
          }).then(() => fetchHistory()).catch(console.error);
          return newSentence;
        });
      }
    } catch (error) {
      console.error("Error recognizing sign:", error);
    } finally {
      processingRef.current = false;
      setIsProcessing(false);
    }
  };

  const clearHistory = async () => {
    try {
      await axios.delete(`${API}/history`);
      setHistory([]);
      toast.success("History cleared");
    } catch (error) {
      toast.error("Failed to clear history");
    }
  };

  const downloadText = () => {
    const text = history.map(h => `${h.sentence} (${Math.round(h.confidence * 100)}%)`).join('\n');
    const blob = new Blob([text], { type: 'text/plain' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'isl-recognition-history.txt';
    a.click();
    toast.success("Downloaded history");
  };

  const resetSentence = () => {
    setCurrentSentence("-");
    setCurrentWord("-");
    setConfidence(0);
  };

  const getConfidenceColor = (conf) => {
    if (conf < 50) return "#EF4444";
    if (conf < 80) return "#F59E0B";
    return "#22C55E";
  };

  const isTrained = config?.trained_words != null;

  return (
    <div className="grid grid-cols-1 md:grid-cols-4 lg:grid-cols-12 gap-1">
      {/* Sidebar */}
      <div className="col-span-1 md:col-span-3 lg:col-span-2 border-r border-white/10 p-4">
        <div className="space-y-4">
          <div>
            <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Controls</h2>
            <div className="space-y-2">
              {!isStreaming ? (
                <Button
                  data-testid="start-camera-btn"
                  onClick={startCamera}
                  className="w-full bg-[#007AFF] hover:bg-[#3395FF] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none"
                >
                  <Camera size={16} weight="regular" className="mr-2" />
                  Start Camera
                </Button>
              ) : (
                <Button
                  data-testid="stop-camera-btn"
                  onClick={stopCamera}
                  className="w-full bg-[#EF4444] hover:bg-[#DC2626] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none"
                >
                  <StopCircle size={16} weight="regular" className="mr-2" />
                  Stop Camera
                </Button>
              )}
              <Button
                data-testid="reset-sentence-btn"
                onClick={resetSentence}
                className="w-full bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-10 rounded-none"
              >
                Reset Sentence
              </Button>
              <Button
                data-testid="toggle-skeleton-btn"
                onClick={() => setShowSkeleton(!showSkeleton)}
                className={`w-full ${showSkeleton ? 'bg-[#007AFF] hover:bg-[#3395FF]' : 'bg-[#121212] hover:bg-[#1C1C1E] border border-white/10'} text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none`}
              >
                Skeleton: {showSkeleton ? 'ON' : 'OFF'}
              </Button>
            </div>
          </div>

          <div className="border-t border-white/10 pt-4">
            <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Model Status</h2>
            <div className="space-y-2">
              <div className="bg-[#121212] border border-white/10 p-3">
                <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Status</div>
                <div className="font-mono text-sm" style={{ color: isTrained ? '#22C55E' : '#F59E0B' }}>
                  {isTrained ? 'TRAINED' : 'UNTRAINED'}
                </div>
              </div>
              <div className="bg-[#121212] border border-white/10 p-3">
                <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Classes</div>
                <div className="font-mono text-lg text-white">{config?.current_words?.length || 0}</div>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Main Video Feed */}
      <div className="col-span-1 md:col-span-3 lg:col-span-7 border-r border-white/10 relative">
        <div className="relative w-full" style={{ height: 'calc(100vh - 260px)' }}>
          <div data-testid="video-feed" className={`relative w-full h-full bg-[#121212] ${isStreaming ? 'tracing-beam' : ''}`}>
            <video
              ref={videoRef}
              autoPlay
              playsInline
              muted
              className="w-full h-full object-cover"
            />
            <canvas ref={canvasRef} style={{ display: 'none' }} />
            <canvas
              ref={skeletonCanvasRef}
              data-testid="skeleton-canvas"
              className="absolute top-0 left-0 w-full h-full pointer-events-none"
            />
            {!isStreaming && (
              <div className="absolute inset-0 flex items-center justify-center">
                <div className="text-center">
                  <VideoCamera size={64} weight="regular" className="mx-auto text-[#52525B] mb-4" />
                  <p className="text-[#A1A1AA] font-mono text-sm uppercase tracking-wider">Camera Offline</p>
                </div>
              </div>
            )}
            <div className="scanline-overlay absolute inset-0 pointer-events-none" />
          </div>
        </div>
      </div>

      {/* Metrics Panel */}
      <div className="col-span-1 md:col-span-4 lg:col-span-3 p-4 flex flex-col gap-4">
        <div>
          <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Live Metrics</h2>
          
          <div className="bg-[#121212] border border-white/10 p-4 mb-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">FPS</div>
            <div data-testid="fps-display" className="font-mono text-3xl" style={{ color: '#007AFF' }}>{fps}</div>
          </div>

          <div className="bg-[#121212] border border-white/10 p-4 mb-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Current Word</div>
            <div data-testid="current-word" className="font-heading text-2xl font-black uppercase tracking-tighter text-white">
              {currentWord}
            </div>
          </div>

          <div className="bg-[#121212] border border-white/10 p-4 mb-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Confidence</div>
            <div data-testid="confidence-score" className="font-mono text-2xl mb-2" style={{ color: getConfidenceColor(confidence) }}>
              {confidence.toFixed(1)}%
            </div>
            <Progress
              value={confidence}
              className="h-2 rounded-none"
              indicatorStyle={{ backgroundColor: getConfidenceColor(confidence) }}
            />
          </div>

          <div className="bg-[#121212] border border-white/10 p-4">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Current Sentence</div>
            <div data-testid="current-sentence" className="text-sm text-white leading-relaxed break-words">
              {currentSentence}
            </div>
          </div>
        </div>
      </div>

      {/* History Panel */}
      <div className="col-span-full border-t border-white/10 p-4">
        <div className="flex items-center justify-between mb-4">
          <h2 className="font-heading text-sm font-black uppercase tracking-tighter">Recognition History</h2>
          <div className="flex gap-2">
            <Button
              data-testid="download-history-btn"
              onClick={downloadText}
              disabled={history.length === 0}
              className="bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-9 px-4 rounded-none"
            >
              Download
            </Button>
            <Button
              data-testid="clear-history-btn"
              onClick={clearHistory}
              disabled={history.length === 0}
              className="bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-9 px-4 rounded-none"
            >
              Clear
            </Button>
          </div>
        </div>
        
        <div data-testid="history-panel" className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-1 max-h-48 overflow-y-auto">
          {history.length === 0 ? (
            <div className="col-span-full text-center py-8 text-[#52525B] font-mono text-sm uppercase tracking-wider">
              No recognition history yet
            </div>
          ) : (
            history.slice(0, 20).map((item, index) => (
              <div key={item.id || index} className="bg-[#121212] border border-white/10 p-3">
                <div className="flex justify-between items-start mb-2">
                  <span className="font-heading text-xs font-black uppercase tracking-tighter text-white">
                    {item.word}
                  </span>
                  <span className="font-mono text-xs" style={{ color: getConfidenceColor(item.confidence * 100) }}>
                    {Math.round(item.confidence * 100)}%
                  </span>
                </div>
                <div className="text-xs text-[#A1A1AA] line-clamp-2">
                  {item.sentence}
                </div>
              </div>
            ))
          )}
        </div>
      </div>
    </div>
  );
}
