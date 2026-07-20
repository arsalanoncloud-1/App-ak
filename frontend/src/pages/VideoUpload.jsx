import { useState, useRef } from "react";
import axios from "axios";
import { Upload, FileVideo, ArrowClockwise } from "@phosphor-icons/react";
import { Button } from "@/components/ui/button";
import { toast } from "sonner";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function VideoUpload() {
  const [file, setFile] = useState(null);
  const [videoUrl, setVideoUrl] = useState(null);
  const [processing, setProcessing] = useState(false);
  const [result, setResult] = useState(null);
  const fileInputRef = useRef(null);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files?.[0];
    if (!selectedFile) return;
    
    if (!selectedFile.type.startsWith("video/")) {
      toast.error("Please select a video file");
      return;
    }
    
    if (selectedFile.size > 50 * 1024 * 1024) {
      toast.error("File too large. Max 50MB");
      return;
    }
    
    setFile(selectedFile);
    setVideoUrl(URL.createObjectURL(selectedFile));
    setResult(null);
  };

  const processVideo = async () => {
    if (!file) return;
    
    setProcessing(true);
    setResult(null);
    
    try {
      const formData = new FormData();
      formData.append("file", file);
      
      const response = await axios.post(`${API}/video/upload`, formData, {
        headers: { "Content-Type": "multipart/form-data" }
      });
      
      setResult(response.data);
      toast.success("Video processed successfully!");
    } catch (error) {
      console.error("Error processing video:", error);
      toast.error(error.response?.data?.detail || "Failed to process video");
    } finally {
      setProcessing(false);
    }
  };

  const getConfidenceColor = (conf) => {
    if (conf < 0.5) return "#EF4444";
    if (conf < 0.8) return "#F59E0B";
    return "#22C55E";
  };

  return (
    <div className="grid grid-cols-1 md:grid-cols-4 lg:grid-cols-12 gap-1">
      {/* Upload Section */}
      <div className="col-span-1 md:col-span-3 lg:col-span-7 border-r border-white/10 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Upload Video</h2>
        
        <div
          onClick={() => fileInputRef.current?.click()}
          data-testid="video-upload-dropzone"
          className="border-2 border-dashed border-white/10 hover:border-white/30 p-8 cursor-pointer transition-colors bg-[#121212]"
        >
          {videoUrl ? (
            <div className="space-y-4">
              <video
                src={videoUrl}
                controls
                className="w-full max-h-96 bg-black"
              />
              <div className="text-xs text-[#A1A1AA] font-mono text-center">
                {file?.name} ({(file?.size / 1024 / 1024).toFixed(2)} MB)
              </div>
            </div>
          ) : (
            <div className="text-center py-16">
              <FileVideo size={64} weight="regular" className="mx-auto text-[#52525B] mb-4" />
              <div className="font-mono text-sm text-[#A1A1AA] uppercase tracking-wider mb-1">
                Click to upload video
              </div>
              <div className="font-mono text-xs text-[#52525B]">
                MP4, WebM, MOV up to 50MB
              </div>
            </div>
          )}
        </div>
        
        <input
          ref={fileInputRef}
          type="file"
          accept="video/*"
          onChange={handleFileChange}
          style={{ display: "none" }}
          data-testid="video-file-input"
        />
        
        <div className="mt-4 flex gap-2">
          <Button
            data-testid="process-video-btn"
            onClick={processVideo}
            disabled={!file || processing}
            className="bg-[#007AFF] hover:bg-[#3395FF] text-white font-mono text-xs uppercase tracking-wider h-10 px-6 rounded-none disabled:opacity-50"
          >
            {processing ? (
              <><ArrowClockwise size={16} className="mr-2 animate-spin" /> Processing...</>
            ) : (
              <><Upload size={16} className="mr-2" /> Process Video</>
            )}
          </Button>
          {file && (
            <Button
              data-testid="clear-video-btn"
              onClick={() => {
                setFile(null);
                setVideoUrl(null);
                setResult(null);
              }}
              className="bg-[#121212] hover:bg-[#1C1C1E] text-white border border-white/10 font-mono text-xs uppercase tracking-wider h-10 px-4 rounded-none"
            >
              Clear
            </Button>
          )}
        </div>
      </div>

      {/* Results Section */}
      <div className="col-span-1 md:col-span-1 lg:col-span-5 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Recognition Result</h2>
        
        {!result ? (
          <div className="bg-[#121212] border border-white/10 p-8 text-center">
            <div className="font-mono text-sm text-[#52525B] uppercase tracking-wider">
              Upload and process a video to see recognition results
            </div>
          </div>
        ) : (
          <div className="space-y-3">
            <div className="bg-[#121212] border border-white/10 p-4">
              <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">Recognized Sentence</div>
              <div data-testid="video-result-sentence" className="font-heading text-xl font-black uppercase tracking-tighter text-white leading-tight break-words">
                {result.sentence || "No confident predictions"}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-1">
              <div className="bg-[#121212] border border-white/10 p-3">
                <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Frames Processed</div>
                <div className="font-mono text-lg text-white">{result.total_frames_processed}</div>
              </div>
              <div className="bg-[#121212] border border-white/10 p-3">
                <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Landmarks</div>
                <div className="font-mono text-lg text-white">{result.landmarks_extracted}</div>
              </div>
            </div>

            <div className="bg-[#121212] border border-white/10 p-3">
              <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-2">All Predictions</div>
              <div className="space-y-1 max-h-64 overflow-y-auto">
                {result.predictions?.map((pred, idx) => (
                  <div key={idx} className="flex justify-between items-center py-1 border-b border-white/5 last:border-0">
                    <span className="font-mono text-xs text-white uppercase">{pred.word}</span>
                    <span className="font-mono text-xs" style={{ color: getConfidenceColor(pred.confidence) }}>
                      {(pred.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
