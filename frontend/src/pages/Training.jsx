import { useEffect, useState, useRef } from "react";
import axios from "axios";
import { Play, ArrowClockwise, Warning } from "@phosphor-icons/react";
import { Button } from "@/components/ui/button";
import { Progress } from "@/components/ui/progress";
import { toast } from "sonner";
import { LineChart, Line, XAxis, YAxis, Tooltip, ResponsiveContainer, Legend, CartesianGrid } from "recharts";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

export default function Training({ config, refreshConfig }) {
  const [status, setStatus] = useState({
    status: "idle",
    current_epoch: 0,
    total_epochs: 0,
    loss: 0,
    accuracy: 0,
    val_loss: 0,
    val_accuracy: 0,
    history: [],
    message: "Ready to train",
    dataset_size: 0,
    num_classes: 0
  });
  const [stats, setStats] = useState({ total_recordings: 0, unique_words: 0, word_counts: {} });
  const [epochs, setEpochs] = useState(50);
  const pollRef = useRef(null);
  const prevStatusRef = useRef("idle");

  useEffect(() => {
    fetchStatus();
    fetchStats();
    pollRef.current = setInterval(() => {
      fetchStatus();
      fetchStats();
    }, 2000);
    return () => {
      if (pollRef.current) clearInterval(pollRef.current);
    };
  }, []);

  // Stop polling when training is not running
  useEffect(() => {
    if (status.status !== "running" && status.status !== "idle") {
      // Slow down polling when completed/failed
      if (pollRef.current) clearInterval(pollRef.current);
      pollRef.current = setInterval(() => {
        fetchStats();
      }, 5000);
    }
  }, [status.status]);

  const fetchStatus = async () => {
    try {
      const response = await axios.get(`${API}/training/status`);
      const newStatus = response.data;
      
      if (newStatus.status === "completed" && prevStatusRef.current === "running") {
        toast.success("Training completed!");
        refreshConfig?.();
      } else if (newStatus.status === "failed" && prevStatusRef.current === "running") {
        toast.error(newStatus.message);
      }
      
      prevStatusRef.current = newStatus.status;
      setStatus(newStatus);
    } catch (error) {
      console.error("Error fetching training status:", error);
    }
  };

  const fetchStats = async () => {
    try {
      const response = await axios.get(`${API}/recordings/stats`);
      setStats(response.data);
    } catch (error) {
      console.error("Error fetching stats:", error);
    }
  };

  const startTraining = async () => {
    if (stats.unique_words < 2) {
      toast.error("Need at least 2 different words with recordings to train");
      return;
    }
    
    try {
      const response = await axios.post(`${API}/training/start`, { epochs });
      if (response.data.success) {
        toast.success("Training started!");
      } else {
        toast.error(response.data.message);
      }
    } catch (error) {
      toast.error("Failed to start training");
    }
  };

  const wordsReady = Object.values(stats.word_counts || {}).filter(c => c >= 2).length;
  const progress = status.total_epochs > 0 ? (status.current_epoch / status.total_epochs) * 100 : 0;

  return (
    <div className="grid grid-cols-1 md:grid-cols-4 lg:grid-cols-12 gap-1">
      {/* Training Config */}
      <div className="col-span-1 md:col-span-3 lg:col-span-3 border-r border-white/10 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Configuration</h2>
        
        <div className="space-y-4">
          <div>
            <label className="text-xs text-[#A1A1AA] uppercase tracking-wider font-mono block mb-2">
              Epochs
            </label>
            <input
              data-testid="epochs-input"
              type="number"
              value={epochs}
              onChange={(e) => setEpochs(Math.max(1, parseInt(e.target.value) || 1))}
              min="1"
              max="200"
              disabled={status.status === "running"}
              className="w-full bg-[#121212] border border-white/10 px-3 py-2 text-white font-mono focus:outline-none focus:border-white/30 rounded-none disabled:opacity-50"
            />
          </div>

          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Dataset Ready</div>
            <div className="font-mono text-lg text-white">{stats.total_recordings} samples</div>
            <div className="text-xs text-[#A1A1AA] mt-1">{wordsReady} words with 2+ samples</div>
          </div>

          {wordsReady < 2 && (
            <div className="bg-[#F59E0B]/10 border border-[#F59E0B] p-3">
              <div className="flex items-start gap-2">
                <Warning size={16} className="text-[#F59E0B] mt-0.5" />
                <div className="text-xs text-[#F59E0B]">
                  Need at least 2 words with 2+ samples each. Go to Data Collection tab.
                </div>
              </div>
            </div>
          )}

          <Button
            data-testid="start-training-btn"
            onClick={startTraining}
            disabled={status.status === "running" || wordsReady < 2}
            className="w-full bg-[#22C55E] hover:bg-[#16A34A] text-white font-mono text-xs uppercase tracking-wider h-10 rounded-none disabled:opacity-50"
          >
            {status.status === "running" ? (
              <><ArrowClockwise size={16} className="mr-2 animate-spin" /> Training...</>
            ) : (
              <><Play size={16} className="mr-2" /> Start Training</>
            )}
          </Button>
        </div>
      </div>

      {/* Training Status & Chart */}
      <div className="col-span-1 md:col-span-1 lg:col-span-9 p-4">
        <h2 className="font-heading text-sm font-black uppercase tracking-tighter mb-3">Training Progress</h2>
        
        <div className="grid grid-cols-2 md:grid-cols-5 gap-1 mb-4">
          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Status</div>
            <div data-testid="training-status" className="font-mono text-lg" style={{
              color: status.status === "completed" ? "#22C55E" :
                     status.status === "running" ? "#007AFF" :
                     status.status === "failed" ? "#EF4444" : "#A1A1AA"
            }}>
              {status.status.toUpperCase()}
            </div>
          </div>
          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Epoch</div>
            <div className="font-mono text-lg text-white">{status.current_epoch}/{status.total_epochs || "-"}</div>
          </div>
          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Loss</div>
            <div className="font-mono text-lg text-[#F59E0B]">{status.loss.toFixed(4)}</div>
          </div>
          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Accuracy</div>
            <div className="font-mono text-lg text-[#22C55E]">{(status.accuracy * 100).toFixed(1)}%</div>
          </div>
          <div className="bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Val Accuracy</div>
            <div className="font-mono text-lg text-[#007AFF]">{(status.val_accuracy * 100).toFixed(1)}%</div>
          </div>
        </div>

        {status.status === "running" && (
          <div className="mb-4">
            <Progress value={progress} className="h-2 rounded-none" indicatorStyle={{ backgroundColor: '#007AFF' }} />
            <div className="text-xs text-[#A1A1AA] font-mono mt-2">{status.message}</div>
          </div>
        )}

        <div className="bg-[#121212] border border-white/10 p-4">
          <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-3">Training Metrics</div>
          {status.history && status.history.length > 0 ? (
            <ResponsiveContainer width="100%" height={300}>
              <LineChart data={status.history}>
                <CartesianGrid stroke="#1C1C1E" strokeDasharray="3 3" />
                <XAxis dataKey="epoch" stroke="#A1A1AA" style={{ fontFamily: 'JetBrains Mono', fontSize: 11 }} />
                <YAxis stroke="#A1A1AA" style={{ fontFamily: 'JetBrains Mono', fontSize: 11 }} />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0A0A0A',
                    border: '1px solid rgba(255, 255, 255, 0.1)',
                    borderRadius: 0,
                    fontFamily: 'JetBrains Mono'
                  }}
                />
                <Legend wrapperStyle={{ fontFamily: 'JetBrains Mono', fontSize: 11 }} />
                <Line type="monotone" dataKey="loss" stroke="#EF4444" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="accuracy" stroke="#22C55E" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_loss" stroke="#F59E0B" strokeWidth={2} dot={false} />
                <Line type="monotone" dataKey="val_accuracy" stroke="#007AFF" strokeWidth={2} dot={false} />
              </LineChart>
            </ResponsiveContainer>
          ) : (
            <div className="text-center py-16 text-[#52525B] font-mono text-sm uppercase tracking-wider">
              No training data yet. Start training to see metrics.
            </div>
          )}
        </div>

        {status.message && (
          <div className="mt-4 bg-[#121212] border border-white/10 p-3">
            <div className="text-xs text-[#A1A1AA] uppercase tracking-wider mb-1">Message</div>
            <div className="text-sm text-white font-mono">{status.message}</div>
          </div>
        )}
      </div>
    </div>
  );
}
