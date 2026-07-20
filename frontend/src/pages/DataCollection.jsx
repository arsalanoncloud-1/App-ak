import { useEffect, useState, useRef } from "react";
import axios from "axios";
import { Camera, Record, StopCircle } from "@phosphor-icons/react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { toast } from "sonner";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function DataCollection({ config }) {
  const [selectedWord, setSelectedWord] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [isStreaming, setIsStreaming] = useState(false);
  const [recordingProgress, setRecordingProgress] = useState(0);
  const [stats, setStats] = useState({ total_recordings: 0, unique_words: 0, word_counts: {} });
  const [searchQuery, setSearchQuery] = useState("");
  
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const streamRef = useRef(null);
  const frameBufferRef = useRef([]);
  const animationFrameRef = useRef(null);
  const isRecordingRef = useRef(false);

  useEffect(() => {
    fetchStats();
    return () => {
      if (streamRef.current) {
        streamRef.current.getTracks().forEach((t) => t.stop());
      }
      if (animationFrameRef.current) {
        cancelAnimationFrame(animationFrameRef.current);
      }
    };
  }, []);

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API}/recordings/stats`);
      setStats(response.data);
    } catch (error) {
      console.error("Error fetching stats:", error);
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
        startFrameLoop();
        toast.success("Camera started");
      }
    } catch (error) {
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
  };

  const startFrameLoop = () => {
    let lastCapture = 0;
    const processFrame = (timestamp) => {
      if (!videoRef.current || !canvasRef.current || !streamRef.current) return;

      const canvas = canvasRef.current;
      const ctx = canvas.getContext('2d');
      
      if (videoRef.current.videoWidth === 0) {
        animationFrameRef.current = requestAnimationFrame(processFrame);
        return;
      }
      
      canvas.width = videoRef.current.videoWidth;
      canvas.height = videoRef.current.videoHeight;
      ctx.drawImage(videoRef.current, 0, 0);

      if (isRecordingRef.current && timestamp - lastCapture >= 100) {
        const frameData = canvas.toDataURL('image/jpeg', 0.7);
        frameBufferRef.current.push(frameData);
        setRecordingProgress(Math.min((frameBufferRef.current.length / 30) * 100, 100));
        lastCapture = timestamp;

        if (frameBufferRef.current.length >= 30) {
          finishRecording();
        }
      }

      animationFrameRef.current = requestAnimationFrame(processFrame);
    };

    animationFrameRef.current = requestAnimationFrame(processFrame);
  };

  const startRecording = () => {
    if (!selectedWord) {
      toast.error("Please select a word first");
      return;
    }
    if (!isStreaming) {
      toast.error("Please start camera first");
      return;
    }
    frameBufferRef.current = [];
    setRecordingProgress(0);
    isRecordingRef.current = true;
    setIsRecording(true);
    toast.info(`Recording ${selectedWord}... Perform the sign now!`);
  };

  const finishRecording = async () => {
    isRecordingRef.current = false;
    setIsRecording(false);
    
    try {
      const frames = [...frameBufferRef.current];
      frameBufferRef.current = [];
      
      const landmarkResponse = await axios.post(`${API}/landmarks/extract`, { frames });
      const { landmarks } = landmarkResponse.data;
      
      const saveResponse = await axios.post(`${API}/recording/save`, {
        word: selectedWord,
        landmarks: landmarks
      });
      
      toast.success(`Saved sample #${saveResponse.data.total_samples_for_word} for ${selectedWord}`);
      await fetchStats();
      setRecordingProgress(0);
    } catch (error) {
      console.error("Error saving recording:", error);
      toast.error("Failed to save recording");
      setRecordingProgress(0);
    }
  };

  const filteredWords = (config?.vocabulary || []).filter(w =>
    w.toLowerCase().includes(searchQuery.toLowerCase())
  );

  const getSamplesCount = (word) => stats.word_counts?.[word] || 0;

  return (
    <div className="grid grid-cols-1 md:grid-cols-4 lg:grid-cols-12 gap-1">
      {/* Word Selector Sidebar */}
      <div className="col-span-1 md:col-span-3 lg:col-span-3 border-r border-white/10 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Select Word</h2>
        
        <input
          data-testid="word-search-input"
          type="text"
          placeholder="Search words..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="w-full bg-[#121212] border border-white/10 px-3 py-2 text-sm text-white font-mono placeholder:text-[#52525B] focus:outline-none focus:border-white/30 rounded-none mb-3"
        />
        
        <div className="space-y-1 max-h-[calc(100vh-340px)] overflow-y-auto">
          {filteredWords.map((word) => {
            const count = getSamplesCount(word);
            return (
              <button
                key={word}
                data-testid={`select-word-${word}`}
                onClick={() => setSelectedWord(word)}
                className={`w-full flex justify-between items-center p-2 border font-mono text-xs uppercase tracking-wider text-left transition-colors ${
                  selectedWord === word
                    ? "bg-[#007AFF] border-[#007AFF] text-white"
                    : "bg-[#121212] border-white/10 text-white hover:bg-[#1C1C1E]"
                }`}
              >
                <span>{word}</span>
                <span className={count >= 10 ? "text-[#22C55E]" : count > 0 ? "text-[#F59E0B]" : "text-[#52525B]"}>
                  {count}
                </span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Camera Feed */}
      <div className="col-span-1 md:col-span-1 lg:col-span-6 border-r border-white/10 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Recording Area</h2>
        
        <div className={`relative w-full aspect-video bg-[#121212] border border-white/10 ${isRecording ? 'tracing-beam' : ''}`}>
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
              <Camera size={64} weight="regular" className="text-[#52525B]" />
            </div>
          )}
          {isRecording && (
            <div className="absolute top-4 right-4 bg-[#EF4444] text-white px-3 py-1 font-mono text-xs uppercase tracking-wider animate-pulse">
              ● Recording
            </div>
          )}
        </div>

        {recordingProgress > 0 && (
          <div className="mt-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2 font-mono">
              Capturing: {Math.round(recordingProgress)}% (30 frames)
            </div>
            <Progress value={recordingProgress} className="h-2 rounded-none" indicatorStyle={{ backgroundColor: '#22C55E' }} />
          </div>
        )}

        <div className="mt-4 flex gap-2">
          {!isStreaming ? (
            <Button
              data-testid="dc-start-camera-btn"
              onClick={startCamera}
              className="flex-1 bg-[#007AFF] hover:bg-[#3395FF] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none"
            >
              <Camera size={16} className="mr-2" />
              Start Camera
            </Button>
          ) : (
            <>
              <Button
                data-testid="dc-stop-camera-btn"
                onClick={stopCamera}
                className="bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-10 rounded-none px-4"
              >
                <StopCircle size={16} />
              </Button>
              <Button
                data-testid="dc-record-btn"
                onClick={startRecording}
                disabled={isRecording || !selectedWord}
                className="flex-1 bg-[#EF4444] hover:bg-[#DC2626] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none disabled:opacity-50"
              >
                <Record size={16} className="mr-2" />
                {isRecording ? `Recording ${selectedWord}...` : `Record ${selectedWord || 'Select Word'}`}
              </Button>
            </>
          )}
        </div>
      </div>

      {/* Dataset Stats */}
      <div className="col-span-1 md:col-span-4 lg:col-span-3 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Dataset</h2>
        
        <div className="space-y-3">
          <div className="bg-[#121212] border border-white/10 p-4">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Total Recordings</div>
            <div data-testid="total-recordings" className="font-mono text-3xl text-[#007AFF]">
              {stats.total_recordings || 0}
            </div>
          </div>
          
          <div className="bg-[#121212] border border-white/10 p-4">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Unique Words</div>
            <div data-testid="unique-words" className="font-mono text-3xl text-white">
              {stats.unique_words || 0}
            </div>
          </div>

          <div className="bg-[#121212] border border-white/10 p-4">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Selected Word</div>
            <div className="font-heading text-lg font-black uppercase tracking-tighter text-white mb-2">
              {selectedWord || "NONE"}
            </div>
            {selectedWord && (
              <>
                <div className="text-xs text-[#A1A1AA] font-mono">
                  {getSamplesCount(selectedWord)} / 10 recommended
                </div>
                <Progress
                  value={Math.min(getSamplesCount(selectedWord) * 10, 100)}
                  className="h-1.5 mt-2 rounded-none"
                  indicatorStyle={{ backgroundColor: getSamplesCount(selectedWord) >= 10 ? '#22C55E' : '#F59E0B' }}
                />
              </>
            )}
          </div>

          <div className="bg-[#121212] border border-white/10 p-4">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Instructions</div>
            <ol className="text-xs text-white space-y-1 leading-relaxed">
              <li>1. Start camera</li>
              <li>2. Select a word</li>
              <li>3. Click Record & perform sign</li>
              <li>4. Repeat 10-30 times per word</li>
              <li>5. Train the model</li>
            </ol>
          </div>
        </div>
      </div>
    </div>
  );
}
