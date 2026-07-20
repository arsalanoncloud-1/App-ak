import { useEffect, useState, useRef } from "react";
import "@/index.css";
import axios from "axios";
import { Camera, VideoCamera, StopCircle, Upload, Download, Trash, Play } from "@phosphor-icons/react";
import { Progress } from "@/components/ui/progress";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

function App() {
  const [isStreaming, setIsStreaming] = useState(false);
  const [fps, setFps] = useState(0);
  const [currentWord, setCurrentWord] = useState("-");
  const [currentSentence, setCurrentSentence] = useState("-");
  const [confidence, setConfidence] = useState(0);
  const [history, setHistory] = useState([]);
  const [config, setConfig] = useState(null);
  const [isProcessing, setIsProcessing] = useState(false);
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const frameBufferRef = useRef([]);
  const animationFrameRef = useRef(null);
  const lastFrameTimeRef = useRef(0);

  useEffect(() => {
    fetchConfig();
    fetchHistory();
  }, []);

  const fetchConfig = async () => {
    try {
      const response = await axios.get(`${API}/config`);
      setConfig(response.data);
    } catch (error) {
      console.error("Error fetching config:", error);
      toast.error("Failed to load configuration");
    }
  };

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
    setIsStreaming(false);
    frameBufferRef.current = [];
    toast.info("Camera stopped");
  };

  const processVideoStream = () => {
    if (!isStreaming && !streamRef.current) return;

    const processFrame = async (timestamp) => {
      if (!videoRef.current || !canvasRef.current) return;

      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      
      ctx.drawImage(videoRef.current, 0, 0);

      if (timestamp - lastFrameTimeRef.current >= 100) {
        const frameData = canvas.toDataURL('image/jpeg', 0.7);
        frameBufferRef.current.push(frameData);

        if (frameBufferRef.current.length >= 30) {
          await recognizeSign();
          frameBufferRef.current = frameBufferRef.current.slice(-15);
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
    if (isProcessing || frameBufferRef.current.length < 30) return;
    
    setIsProcessing(true);
    try {
      const frames = frameBufferRef.current.slice(-30);
      
      const landmarkResponse = await axios.post(`${API}/landmarks/extract`, {
        frames: frames
      });

      const { landmarks } = landmarkResponse.data;

      const predictionResponse = await axios.post(`${API}/predict`, {
        landmarks: landmarks
      });

      const { predicted_word, confidence: conf } = predictionResponse.data;
      
      setCurrentWord(predicted_word);
      setConfidence(conf * 100);
      
      const newSentence = currentSentence === "-" ? predicted_word : `${currentSentence} ${predicted_word}`;
      setCurrentSentence(newSentence);

      await axios.post(`${API}/history`, {
        word: predicted_word,
        sentence: newSentence,
        confidence: conf
      });
      
      await fetchHistory();
    } catch (error) {
      console.error("Error recognizing sign:", error);
    } finally {
      setIsProcessing(false);
    }
  };

  const clearHistory = async () => {
    try {
      await axios.delete(`${API}/history`);
      setHistory([]);
      toast.success("History cleared");
    } catch (error) {
      console.error("Error clearing history:", error);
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

  return (
    <div className="min-h-screen bg-[#0A0A0A] text-white">
      {/* Header */}
      <div className="border-b border-white/10 p-4">
        <div className="flex items-center justify-between">
          <div>
            <h1 className="font-heading text-2xl font-black uppercase tracking-tighter text-white">
              ISL Recognition System
            </h1>
            <p className="text-sm text-[#A1A1AA] mt-1">Continuous Indian Sign Language Recognition</p>
          </div>
          <div className="flex items-center gap-4">
            <div className="flex items-center gap-2">
              <div className={`w-2 h-2 rounded-full ${isStreaming ? 'bg-[#22C55E]' : 'bg-[#52525B]'}`} />
              <span className="font-mono text-sm uppercase tracking-wider text-[#A1A1AA]">
                {isStreaming ? 'LIVE' : 'OFFLINE'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Main Grid */}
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
                    className="w-full bg-[#007AFF] hover:bg-[#3395FF] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none border-none"
                  >
                    <Camera size={16} weight="regular" className="mr-2" />
                    Start Camera
                  </Button>
                ) : (
                  <Button
                    data-testid="stop-camera-btn"
                    onClick={stopCamera}
                    className="w-full bg-[#EF4444] hover:bg-[#DC2626] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none border-none"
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
              </div>
            </div>

            <div className="border-t border-white/10 pt-4">
              <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">System Info</h2>
              <div className="space-y-2">
                <div className="bg-[#121212] border border-white/10 p-3">
                  <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Vocabulary</div>
                  <div className="font-mono text-lg text-white">{config?.vocabulary_size || 100}</div>
                </div>
                <div className="bg-[#121212] border border-white/10 p-3">
                  <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Sentences</div>
                  <div className="font-mono text-lg text-white">{config?.sentences?.length || 50}</div>
                </div>
              </div>
            </div>
          </div>
        </div>

        {/* Main Video Feed */}
        <div className="col-span-1 md:col-span-3 lg:col-span-7 border-r border-white/10 relative">
          <div className="relative w-full" style={{ height: 'calc(100vh - 200px)' }}>
            <div data-testid="video-feed" className={`w-full h-full bg-[#121212] ${isStreaming ? 'tracing-beam' : ''}`}>
              <video
                ref={videoRef}
                autoPlay
                playsInline
                muted
                className="w-full h-full object-cover"
              />
              <canvas ref={canvasRef} style={{ display: 'none' }} />
              {!isStreaming && (
                <div className="absolute inset-0 flex items-center justify-center">
                  <div className="text-center">
                    <VideoCamera size={64} weight="regular" className="mx-auto text-[#52525B] mb-4" />
                    <p className="text-[#A1A1AA] font-mono text-sm uppercase tracking-wider">Camera Offline</p>
                  </div>
                </div>
              )}
              <div className="scanline-overlay absolute inset-0" />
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
              <Progress value={confidence} className="h-2" style={{ backgroundColor: '#1C1C1E' }} indicatorClassName="transition-all" indicatorStyle={{ backgroundColor: getConfidenceColor(confidence) }} />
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
                <Download size={14} weight="regular" className="mr-2" />
                Download
              </Button>
              <Button
                data-testid="clear-history-btn"
                onClick={clearHistory}
                disabled={history.length === 0}
                className="bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-9 px-4 rounded-none"
              >
                <Trash size={14} weight="regular" className="mr-2" />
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
    </div>
  );
}

export default App;
