import { useEffect, useState } from "react";
import "@/index.css";
import axios from "axios";
import { Broadcast, Database, ChartLine, VideoCamera } from "@phosphor-icons/react";
import Recognition from "@/pages/Recognition";
import DataCollection from "@/pages/DataCollection";
import Training from "@/pages/Training";
import VideoUpload from "@/pages/VideoUpload";

const BACKEND_URL = process.env.REACT_APP_BACKEND_URL;
const API = `${BACKEND_URL}/api`;

const TABS = [
  { id: "recognition", label: "Recognition", icon: Broadcast },
  { id: "data", label: "Data Collection", icon: Database },
  { id: "training", label: "Training", icon: ChartLine },
  { id: "video", label: "Video Upload", icon: VideoCamera }
];

function App() {
  const [config, setConfig] = useState(null);
  const [activeTab, setActiveTab] = useState("recognition");

  useEffect(() => {
    fetchConfig();
  }, []);

  const fetchConfig = async () => {
    try {
      const response = await axios.get(`${API}/config`);
      setConfig(response.data);
    } catch (error) {
      console.error("Error fetching config:", error);
    }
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
              <div className={`w-2 h-2 rounded-full ${config?.trained_words ? 'bg-[#22C55E]' : 'bg-[#F59E0B]'}`} />
              <span data-testid="model-status" className="font-mono text-sm uppercase tracking-wider text-[#A1A1AA]">
                {config?.trained_words ? `TRAINED (${config.trained_words.length} CLASSES)` : 'UNTRAINED'}
              </span>
            </div>
          </div>
        </div>
      </div>

      {/* Tab Navigation */}
      <div className="border-b border-white/10 flex overflow-x-auto">
        {TABS.map((tab) => {
          const Icon = tab.icon;
          const isActive = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              data-testid={`tab-${tab.id}`}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-6 py-3 font-mono text-xs uppercase tracking-wider border-r border-white/10 transition-colors whitespace-nowrap ${
                isActive
                  ? "bg-[#121212] text-white border-b-2 border-b-[#007AFF]"
                  : "bg-transparent text-[#A1A1AA] hover:bg-[#121212] hover:text-white border-b-2 border-b-transparent"
              }`}
            >
              <Icon size={16} weight="regular" />
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Tab Content */}
      <div>
        {activeTab === "recognition" && <Recognition config={config} refreshConfig={fetchConfig} />}
        {activeTab === "data" && <DataCollection config={config} />}
        {activeTab === "training" && <Training config={config} refreshConfig={fetchConfig} />}
        {activeTab === "video" && <VideoUpload />}
      </div>
    </div>
  );
}

export default App;
