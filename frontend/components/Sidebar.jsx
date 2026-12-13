
import React from "react";

import {
  Leaf,
  LayoutDashboard,
  Upload,
  Activity,
  Brain,
  BarChart3,
  Settings,
  Database,
} from "lucide-react";

function Sidebar({ activePage, setActivePage, sidebarOpen }) {
  const navigation = [
    { name: "Dashboard", icon: LayoutDashboard },
    { name: "Dataset Analysis", icon: Database },
    { name: "Upload Dataset", icon: Upload },
    { name: "Model Training", icon: Brain },
    { name: "Prediction", icon: Activity },
    { name: "Visualization", icon: BarChart3 },
  ];

  return (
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
          className={`nav-item ${
            activePage === "Settings" ? "active" : ""
          }`}
          onClick={() => setActivePage("Settings")}
          title="Settings"
        >
          <Settings size={19} />

          {sidebarOpen && <span>Settings</span>}
        </button>
      </div>
    </aside>
  );
}

export default Sidebar;
