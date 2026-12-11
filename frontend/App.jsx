
import React, { useState } from "react";
import {
  Leaf,
  LayoutDashboard,
  Upload,
  Activity,
  Brain,
  BarChart3,
  Settings,
  Menu,
  Sprout,
  ShieldCheck,
  Database,
  ArrowUpRight,
} from "lucide-react";

function App() {
  const [activePage, setActivePage] = useState("Dashboard");
  const [sidebarOpen, setSidebarOpen] = useState(true);

  const navigation = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Dataset Analysis", icon: Database },
    { name: "Upload Dataset", icon: Upload },
    { name: "Model Training", icon: Brain },
    { name: "Prediction", icon: Activity },
    { name: "Visualization", icon: BarChart3 },
  ];

  const stats = [
    {
      title: "Project Status",
      value: "Development",
      description: "Backend and frontend integration",
      icon: Activity,
    },
    {
      title: "ML Algorithm",
      value: "Random Forest",
      description: "Crop disease classification",
      icon: Brain,
    },
    {
      title: "Data Processing",
      value: "Enabled",
      description: "Hyperspectral data pipeline",
      icon: Database,
    },
    {
      title: "System Health",
      value: "Monitoring",
      description: "API connectivity pending verification",
      icon: ShieldCheck,
    },
  ];

  return (
    <div className="app-container">
      <aside className={`sidebar ${sidebarOpen ? "" : "collapsed"}`}>
        <div className="brand">
          <div className="brand-icon">
            <Leaf size={25} />
          </div>
          {sidebarOpen && (
            <div>
              <h2>TerraSpectra</h2>
              <span>Crop Health Intelligence</span>
            </div>
          )}
        </div>

        <p className="menu-label">
          {sidebarOpen ? "MAIN MENU" : "MENU"}
        </p>

        <nav>
          {navigation.map((item) => {
            const Icon = item.icon;

            return (
              <button
                key={item.name}
                className={`nav-item ${
                  activePage === item.name ? "active" : ""
                }`}
                onClick={() => setActivePage(item.name)}
                title={item.name}
              >
                <Icon size={19} />
                {sidebarOpen && <span>{item.name}</span>}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-bottom">
          <button
            className="nav-item"
            onClick={() => setActivePage("Settings")}
          >
            <Settings size={19} />
            {sidebarOpen && <span>Settings</span>}
          </button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <button
            className="menu-button"
            onClick={() => setSidebarOpen(!sidebarOpen)}
          >
            <Menu size={22} />
          </button>

          <div className="breadcrumb">
            <span>TerraSpectra</span>
            <span>/</span>
            <strong>{activePage}</strong>
          </div>

          <div className="topbar-right">
            <span className="system-status">
              <span className="status-dot"></span>
              Prototype
            </span>
          </div>
        </header>

        <section className="dashboard-content">
          <div className="welcome-section">
            <div>
              <p className="eyebrow">HYPERSPECTRAL AGRICULTURE PLATFORM</p>
              <h1>{activePage}</h1>
              <p className="welcome-description">
                Monitor crop health and analyze hyperspectral datasets
                using machine learning.
              </p>
            </div>

            <div className="welcome-icon">
              <Sprout size={55} />
            </div>
          </div>

          {activePage === "Dashboard" ? (
            <>
              <div className="section-heading">
                <div>
                  <h2>System Overview</h2>
                  <p>Overview of the TerraSpectra platform.</p>
                </div>
              </div>

              <div className="stats-grid">
                {stats.map((stat) => {
                  const Icon = stat.icon;

                  return (
                    <div className="stat-card" key={stat.title}>
                      <div className="stat-top">
                        <div className="stat-icon">
                          <Icon size={22} />
                        </div>
                        <ArrowUpRight size={18} className="muted-icon" />
                      </div>

                      <p className="stat-title">{stat.title}</p>
                      <h3>{stat.value}</h3>
                      <p className="stat-description">
                        {stat.description}
                      </p>
                    </div>
                  );
                })}
              </div>

              <div className="content-grid">
                <div className="panel workflow-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>Project Workflow</h2>
                      <p>Core processing pipeline</p>
                    </div>
                    <Activity size={21} />
                  </div>

                  <div className="workflow-list">
                    {[
                      ["01", "Dataset Collection", "Hyperspectral image input"],
                      ["02", "Preprocessing", "Data cleaning and normalization"],
                      ["03", "Feature Extraction", "Spectral feature analysis"],
                      ["04", "Model Training", "Random Forest classification"],
                      ["05", "Disease Prediction", "Crop health classification"],
                    ].map((step) => (
                      <div className="workflow-step" key={step[0]}>
                        <div className="step-number">{step[0]}</div>
                        <div>
                          <h4>{step[1]}</h4>
                          <p>{step[2]}</p>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="panel about-panel">
                  <div className="panel-heading">
                    <div>
                      <h2>About TerraSpectra</h2>
                      <p>Project information</p>
                    </div>
                    <Leaf size={21} />
                  </div>

                  <div className="about-content">
                    <div className="about-icon">
                      <Sprout size={34} />
                    </div>

                    <h3>Smarter Crop Health Analysis</h3>

                    <p>
                      TerraSpectra is designed to analyze hyperspectral
                      crop data and identify potential disease conditions
                      using machine learning.
                    </p>

                    <div className="technology-tags">
                      <span>Python</span>
                      <span>FastAPI</span>
                      <span>React</span>
                      <span>Scikit-learn</span>
                    </div>
                  </div>
                </div>
              </div>
            </>
          ) : (
            <div className="panel placeholder-panel">
              <div className="placeholder-icon">
                <Activity size={35} />
              </div>
              <h2>{activePage}</h2>
              <p>
                This module will be connected to the TerraSpectra
                backend in the next development steps.
              </p>
            </div>
          )}

          <footer>
            <span>TerraSpectra © 2026</span>
            <span>Hyperspectral Crop Disease Detection System</span>
          </footer>
        </section>
      </main>
    </div>
  );
}

export default App;
