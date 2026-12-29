import { HashRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import {
  ChakraProvider,
  createSystem,
  defaultConfig,
} from '@chakra-ui/react';
import Layout from './layout/Layout';
import Home from './components/Home';
import ConversationsPage from './components/ConversationsPage';
import ProjectsPage from './components/ProjectsPage';
import ProjectView from './components/ProjectView';
import AgentsPage from './components/AgentsPage';
import TasksPage from './components/TasksPage';
import ModelStatusPage from './components/ModelStatusPage';
import RunHealthPage from './components/RunHealthPage';
import SettingsPage from './components/SettingsPage';
import UberChat from './components/UberChat';
import WorkflowEditor from './components/WorkflowEditor';
import KnowledgePage from './components/KnowledgePage';
import SkillsPage from './components/SkillsPage';
import ImprovePage from './components/ImprovePage';
import CatalogPage from './components/CatalogPage';
import MemoryPage from './components/MemoryPage';
import ApprovalsPage from './components/ApprovalsPage';
import AutomationPage from './components/AutomationPage';
import { ColorModeProvider } from './components/ui/color-mode';
import { Toaster } from './components/ui/toaster';
import { AgentSocketProvider } from './contexts/WebSocketContext';
import './App.css';

const system = createSystem(defaultConfig);

function App() {
  return (
    <ChakraProvider value={system}>
      <ColorModeProvider>
        <AgentSocketProvider>
          <Router>
            <Layout>
              <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/conversations" element={<ConversationsPage />} />
              <Route path="/conversations/:convId" element={<ConversationsPage />} />
              <Route path="/projects" element={<ProjectsPage />} />
              <Route path="/projects/:name" element={<ProjectView />} />
              <Route path="/projects/:name/tickets/:taskId" element={<ProjectView />} />
              <Route path="/agents" element={<AgentsPage />} />
              <Route path="/agents/:agentName" element={<AgentsPage />} />
              <Route path="/knowledge" element={<KnowledgePage />} />
              <Route path="/skills" element={<SkillsPage />} />
              <Route path="/improve" element={<ImprovePage />} />
              <Route path="/models" element={<CatalogPage />} />
              <Route path="/memory" element={<MemoryPage />} />
              <Route path="/approvals" element={<ApprovalsPage />} />
              <Route path="/automation" element={<AutomationPage />} />
              <Route path="/models/:entryName" element={<CatalogPage />} />
              <Route path="/tasks" element={<TasksPage />} />
              <Route path="/workflows" element={<WorkflowEditor />} />
              <Route path="/workflows/:workflowIdParam" element={<WorkflowEditor />} />
              <Route path="/uber" element={<UberChat />} />
              <Route path="/model-status" element={<ModelStatusPage />} />
              <Route path="/status" element={<Navigate to="/model-status" replace />} />
              <Route path="/health" element={<RunHealthPage />} />
              <Route path="/settings" element={<SettingsPage />} />
              </Routes>
            </Layout>
          </Router>
        </AgentSocketProvider>
        <Toaster />
      </ColorModeProvider>
    </ChakraProvider>
  );
}

export default App;
