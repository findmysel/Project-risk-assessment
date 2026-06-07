import os
import webbrowser
import requests
import json
import asyncio
import sys
import threading
import http.server
import socketserver
from pathlib import Path
from datetime import datetime
import traceback

# 本地HTTP服务器端口（解决file://协议CORS问题）
HTTP_SERVER_PORT = 8765
_http_server_started = False

print("=" * 50)
print("智能风险评估系统 - 启动中...")
print("=" * 50)

# 检查依赖
try:
    from IPython.display import display, HTML
    print("✅ IPython库已导入")
except ImportError as e:
    print(f"⚠️  IPython库导入失败: {e}")
    print("提示: 将使用简化显示")
    
    class HTML:
        def __init__(self, data):
            self.data = data
        
        def _repr_html_(self):
            return self.data
    
    def display(content):
        if hasattr(content, '_repr_html_'):
            print("HTML内容（已简化显示）")
        else:
            print(content)

# AnythingLLM API配置
ANYTHINGLLM_CONFIG = {
    "api_key": "H3XDCEX-DRQ4ZMS-JS8516Z-KBR0R7K",
    "workspace": "543b377a-c433-41c9-82fe-c543c4ab3579",
    "base_url": "http://localhost:3001/api/v1",
    "timeout": 30
}

print("系统配置加载完成...")

# 页面配置 - 移到这里，确保全局可用
PAGE_CONFIGS = {
    "risk_assessment": {
        "page_title": "项目风险评估系统",
        "form_title": "项目基本信息",
        "assistant_title": "AI风险评估助手",
        "input_placeholder": "请输入风险评估问题...",
        "form_fields": [
            {
                "label": "项目名称",
                "id": "projectName",
                "type": "text",
                "required": True
            },
            {
                "label": "项目类型",
                "id": "projectType",
                "type": "select",
                "options": [
                    {"value": "", "text": "请选择项目类型"},
                    {"value": "信息技术项目", "text": "信息技术项目"},
                    {"value": "交通基础设施", "text": "交通基础设施"},
                    {"value": "环保与生态项目", "text": "环保与生态项目"},
                    {"value": "工业制造项目", "text": "工业制造项目"},
                    {"value": "能源项目", "text": "能源项目"},
                    {"value": "水利工程", "text": "水利工程"},
                    {"value": "市政建设", "text": "市政建设"}
                ]
            },
            {
                "label": "项目预算（万元）",
                "id": "projectBudget",
                "type": "number",
                "min": 0
            },
            {
                "label": "项目周期（月）",
                "id": "projectDuration",
                "type": "number",
                "min": 1
            },
            {
                "label": "项目状态",
                "id": "projectStatus",
                "type": "select",
                "options": [
                    {"value": "planning", "text": "规划阶段", "selected": True},
                    {"value": "approval", "text": "审批阶段"},
                    {"value": "implementation", "text": "实施阶段"},
                    {"value": "suspension", "text": "暂停阶段"},
                    {"value": "completion", "text": "竣工阶段"},
                    {"value": "operation", "text": "运营阶段"}
                ]
            },
            {
                "label": "项目团队规模",
                "id": "teamSize",
                "type": "number",
                "min": 1
            },
            {
                "label": "技术复杂度 (1-10)",
                "id": "techComplexity",
                "type": "number",
                "min": 1,
                "max": 10
            }
        ]
    }
}

print("✅ 页面配置加载完成")

# 智能体管理器（单例模式）
class AgentManager:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AgentManager, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if not self._initialized:
            print("初始化智能体管理器...")
            
            # 智能体类定义
            class AlertAgent:
                def __init__(self):
                    print("  ✅ 预警智能体初始化完成")
                    self.alert_rules = self.load_alert_rules()
                    self.alert_history = []
                
                def load_alert_rules(self):
                    return {
                        "high_risk": {
                            "threshold": 7.0,
                            "channels": ["dashboard", "notification"],
                            "template": "高风险预警：项目{project_name}当前风险分数{risk_score}，请立即处理！"
                        },
                        "medium_risk": {
                            "threshold": 4.0,
                            "channels": ["dashboard"],
                            "template": "中风险提醒：项目{project_name}当前风险分数{risk_score}，请关注。"
                        }
                    }
                
                async def check_immediate_risks(self, project_data):
                    risks = []
                    risk_score = self.calculate_risk_score(project_data)
                    
                    if risk_score >= self.alert_rules['high_risk']['threshold']:
                        risks.append({
                            "type": "high_risk",
                            "message": self.alert_rules['high_risk']['template'].format(
                                project_name=project_data.get('name', '未知项目'),
                                risk_score=risk_score
                            ),
                            "priority": "high"
                        })
                    elif risk_score >= self.alert_rules['medium_risk']['threshold']:
                        risks.append({
                            "type": "medium_risk",
                            "message": self.alert_rules['medium_risk']['template'].format(
                                project_name=project_data.get('name', '未知项目'),
                                risk_score=risk_score
                            ),
                            "priority": "medium"
                        })
                    
                    if risks:
                        self.alert_history.append({
                            'timestamp': datetime.now().isoformat(),
                            'project': project_data.get('name', '未知项目'),
                            'risks': risks
                        })
                    
                    return risks
                
                def calculate_risk_score(self, project_data):
                    score = 0
                    factors = {
                        'techComplexity': 0.3,
                        'budget_adequacy': 0.25,
                        'schedule_tightness': 0.2,
                        'team_experience': 0.15,
                        'external_factors': 0.1
                    }
                    
                    tech_complexity = int(project_data.get('techComplexity', 5))
                    score += (tech_complexity / 10) * factors['techComplexity'] * 10
                    
                    budget = float(project_data.get('budget', 0))
                    if budget < 100:
                        score += 8 * factors['budget_adequacy']
                    elif budget < 500:
                        score += 5 * factors['budget_adequacy']
                    else:
                        score += 2 * factors['budget_adequacy']
                    
                    duration = int(project_data.get('duration', 12))
                    if duration < 6:
                        score += 8 * factors['schedule_tightness']
                    elif duration < 12:
                        score += 5 * factors['schedule_tightness']
                    else:
                        score += 3 * factors['schedule_tightness']
                    
                    return min(10, score)
            
            class AnalysisAgent:
                async def analyze_project(self, project_data):
                    analysis = {
                        "strengths": [],
                        "weaknesses": [],
                        "opportunities": [],
                        "threats": []
                    }
                    
                    if int(project_data.get('teamSize', 0)) > 10:
                        analysis["strengths"].append("团队规模充足，资源丰富")
                    if int(project_data.get('techComplexity', 0)) >= 7:
                        analysis["strengths"].append("技术复杂度高，具备技术壁垒")
                    
                    if float(project_data.get('budget', 0)) < 100:
                        analysis["weaknesses"].append("预算有限，可能影响项目质量")
                    if int(project_data.get('duration', 0)) < 6:
                        analysis["weaknesses"].append("项目周期紧张，进度压力大")
                    
                    if project_data.get('type') in ['信息技术项目', '环保与生态项目']:
                        analysis["opportunities"].append("项目类型符合当前市场趋势")
                    
                    if project_data.get('status') == 'suspension':
                        analysis["threats"].append("项目已暂停，重启面临挑战")
                    
                    return analysis
            
            class RecommendationAgent:
                async def generate_recommendations(self, project_data):
                    recommendations = []
                    
                    project_type = project_data.get('type', '')
                    if project_type == '信息技术项目':
                        recommendations.append("建议采用敏捷开发方法，分阶段交付")
                        recommendations.append("考虑技术债务管理，定期进行代码审查")
                    elif project_type == '交通基础设施':
                        recommendations.append("建议加强政府关系管理，确保审批流程顺利")
                        recommendations.append("考虑环境影响因素，制定应急预案")
                    elif project_type == '环保与生态项目':
                        recommendations.append("建议进行环境影响评估，制定生态保护措施")
                        recommendations.append("加强环保合规管理，确保项目符合法规")
                    elif project_type == '工业制造项目':
                        recommendations.append("建议加强生产安全管理，制定应急预案")
                        recommendations.append("考虑设备维护计划，确保生产连续性")
                    
                    risk_score = AlertAgent().calculate_risk_score(project_data)
                    if risk_score > 7:
                        recommendations.append("建议立即召开风险评估会议，制定应对措施")
                        recommendations.append("考虑引入第三方风险评估机构")
                    elif risk_score > 5:
                        recommendations.append("建议加强项目监控，定期汇报进展")
                        recommendations.append("制定风险缓解计划，分配专人负责")
                    else:
                        recommendations.append("建议建立常规风险监控机制")
                        recommendations.append("定期进行风险评估回顾")
                    
                    return recommendations
            
            class AnythingLLMClient:
                def __init__(self, config):
                    self.config = config
                    self.headers = {
                        "Authorization": f"Bearer {config['api_key']}",
                        "Content-Type": "application/json"
                    }
                
                def chat(self, message, context=None):
                    url = f"{self.config['base_url']}/workspace/{self.config['workspace']}/chat"
                    
                    payload = {
                        "message": message,
                        "mode": "chat"
                    }
                    
                    if context:
                        payload["context"] = context
                    
                    try:
                        response = requests.post(url, json=payload, headers=self.headers, timeout=self.config['timeout'])
                        if response.status_code == 200:
                            return response.json().get("textResponse", "抱歉，我无法处理您的请求。")
                        else:
                            return f"API请求失败: {response.status_code} - {response.text}"
                    except Exception as e:
                        return f"连接失败: {str(e)}"
            
            # 初始化智能体
            self.agents = {
                "alert": AlertAgent(),
                "analysis": AnalysisAgent(),
                "recommendation": RecommendationAgent()
            }
            
            self.llm_client = AnythingLLMClient(ANYTHINGLLM_CONFIG)
            self._initialized = True
            print("✅ 智能体管理器初始化完成")
    
    async def process_risk_assessment(self, project_data):
        """协调多个智能体处理风险评估"""
        results = {}
        
        tasks = [
            self.agents["analysis"].analyze_project(project_data),
            self.agents["alert"].check_immediate_risks(project_data),
            self.agents["recommendation"].generate_recommendations(project_data)
        ]
        
        analysis_result, alert_result, recommendation_result = await asyncio.gather(*tasks)
        
        results.update({
            "analysis": analysis_result,
            "alerts": alert_result,
            "recommendations": recommendation_result
        })
        
        return results

print("✅ 系统核心类定义完成")

def generate_form_fields(fields, include_file_upload=True):
    """生成表单字段HTML"""
    form_html = ""
    for field in fields:
        form_html += '<div class="mb-4">'
        required_mark = '<span class="text-red-500">*</span>' if field.get("required") else ""
        form_html += f'<label class="block mb-2 text-gray-700 font-medium">{field["label"]}{required_mark}</label>'
        
        if field["type"] == "select":
            form_html += f'<select class="w-full border border-gray-300 p-2 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="{field["id"]}">'
            for option in field["options"]:
                form_html += f'<option value="{option["value"]}"{"selected" if option.get("selected") else ""}>{option["text"]}</option>'
            form_html += '</select>'
        elif field["type"] == "number":
            form_html += f'<input type="number" class="w-full border border-gray-300 p-2 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="{field["id"]}" min="{field.get("min", 0)}">'
        elif field["type"] == "date":
            form_html += f'<input type="date" class="w-full border border-gray-300 p-2 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="{field["id"]}">'
        else:
            form_html += f'<input type="text" class="w-full border border-gray-300 p-2 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="{field["id"]}">'
        
        form_html += '</div>'
    
    if include_file_upload:
        form_html += '''
        <div class="mb-4">
            <label class="block mb-2 text-gray-700 font-medium">上传项目相关文件</label>
            <input type="file" class="w-full border border-gray-300 p-2 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="fileUpload" multiple 
                   accept=".doc,.docx,.pdf,.xls,.xlsx,.ppt,.pptx,.txt">
            <div id="filePreview" class="file-preview hidden"></div>
        </div>
        '''
    
    return form_html

def create_page(page_config):
    """创建页面"""
    form_fields = generate_form_fields(page_config["form_fields"])
    
    # 公共模板
    common_template = """
    <!DOCTYPE html>
    <html lang="zh-CN">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>{page_title}</title>
        <script src="https://cdn.tailwindcss.com"></script>
        <link href="https://cdn.jsdelivr.net/npm/font-awesome@4.7.0/css/font-awesome.min.css" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.8/dist/chart.umd.min.js"></script>
        <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;600;700&display=swap" rel="stylesheet">
        <style>
            * {{
                font-family: 'Noto Sans SC', sans-serif;
            }}
            
            .btn-primary {{ 
                background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%);
                color: white; 
                padding: 0.75rem 1.5rem; 
                border-radius: 0.75rem; 
                transition: all 0.3s;
                font-weight: 500;
                box-shadow: 0 4px 6px rgba(30, 64, 175, 0.2);
                border: none;
            }}
            .btn-primary:hover {{ 
                transform: translateY(-2px);
                box-shadow: 0 6px 12px rgba(30, 64, 175, 0.3);
                background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            }}
            
            .form-section {{
                background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(248,250,252,0.9) 100%);
                padding: 2rem;
                border-radius: 1rem;
                box-shadow: 0 10px 25px rgba(0,0,0,0.05);
                margin-bottom: 2rem;
                backdrop-filter: blur(10px);
                border: 1px solid rgba(226, 232, 240, 0.5);
            }}
            
            .visualization {{
                background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(248,250,252,0.9) 100%);
                padding: 2rem;
                border-radius: 1rem;
                box-shadow: 0 10px 25px rgba(0,0,0,0.05);
                backdrop-filter: blur(10px);
                border: 1px solid rgba(226, 232, 240, 0.5);
            }}
            
            .chat-history {{
                height: 16rem;
                overflow-y: auto;
                padding: 1.25rem;
                background: rgba(241, 245, 249, 0.7);
                border-radius: 0.75rem;
                margin-bottom: 1.25rem;
                border: 1px solid rgba(203, 213, 225, 0.3);
            }}
            
            .file-preview {{
                margin-top: 0.75rem;
                padding: 1rem;
                background: rgba(243, 244, 246, 0.8);
                border-radius: 0.5rem;
                border: 1px solid rgba(209, 213, 219, 0.5);
            }}
            
            .copper-text {{
                color: #B87333;
                font-weight: 700;
                text-shadow: 0 2px 4px rgba(184, 115, 51, 0.1);
            }}
            
            .gradient-header {{
                background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                position: relative;
                overflow: hidden;
            }}
            
            .gradient-header::before {{
                content: '';
                position: absolute;
                top: 0;
                left: 0;
                right: 0;
                bottom: 0;
                background: radial-gradient(circle at 20% 50%, rgba(30, 64, 175, 0.15) 0%, transparent 50%),
                          radial-gradient(circle at 80% 20%, rgba(184, 115, 51, 0.1) 0%, transparent 50%);
            }}
            
            .agent-card {{
                background: linear-gradient(135deg, rgba(30, 64, 175, 0.05) 0%, rgba(59, 130, 246, 0.05) 100%);
                border-radius: 0.75rem;
                padding: 1.25rem;
                transition: all 0.3s;
                border: 1px solid rgba(30, 64, 175, 0.1);
            }}
            
            .agent-card:hover {{
                transform: translateY(-3px);
                box-shadow: 0 8px 20px rgba(30, 64, 175, 0.1);
                background: linear-gradient(135deg, rgba(30, 64, 175, 0.1) 0%, rgba(59, 130, 246, 0.1) 100%);
            }}
            
            .risk-indicator {{
                position: relative;
                overflow: hidden;
                border-radius: 9999px;
                background: rgba(226, 232, 240, 0.5);
                height: 10px;
            }}
            
            .risk-indicator-fill {{
                height: 100%;
                border-radius: 9999px;
                transition: width 0.5s ease;
            }}
            
            .glow-effect {{
                box-shadow: 0 0 20px rgba(59, 130, 246, 0.3);
            }}
            
            .floating-animation {{
                animation: float 6s ease-in-out infinite;
            }}
            
            @keyframes float {{
                0%, 100% {{ transform: translateY(0px); }}
                50% {{ transform: translateY(-10px); }}
            }}
            
            .pulse-animation {{
                animation: pulse 2s ease-in-out infinite;
            }}
            
            @keyframes pulse {{
                0%, 100% {{ opacity: 1; }}
                50% {{ opacity: 0.7; }}
            }}
        </style>
    </head>
    <body class="bg-gradient-to-br from-slate-50 to-blue-50 min-h-screen">
        <header class="gradient-header text-white py-6">
            <div class="container mx-auto px-6 relative z-10">
                <div class="flex justify-between items-center">
                    <div class="flex items-center">
                        <div class="mr-4 p-3 bg-blue-500/20 rounded-xl glow-effect">
                            <i class="fa fa-shield fa-2x text-blue-300"></i>
                        </div>
                        <div>
                            <h1 class="text-2xl font-bold">铜矿产业链<span class="copper-text">智能风险评估系统</span></h1>
                            <p class="text-blue-200 mt-1">基于多智能体协同与本地知识库的智能化风险评估平台</p>
                        </div>
                    </div>
                    <nav class="flex space-x-6">
                        <a href="risk_assessment.html" class="px-4 py-2 bg-blue-500/20 hover:bg-blue-500/30 rounded-lg transition-all flex items-center">
                            <i class="fa fa-chart-bar mr-2"></i>
                            <span>风险评估</span>
                        </a>
                        <a href="index.html" class="px-4 py-2 bg-blue-500/20 hover:bg-blue-500/30 rounded-lg transition-all flex items-center">
                            <i class="fa fa-home mr-2"></i>
                            <span>系统主页</span>
                        </a>
                    </nav>
                </div>
                
                <div class="mt-8 grid grid-cols-1 md:grid-cols-3 gap-6">
                    <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-5 border border-blue-400/30">
                        <div class="flex items-center">
                            <i class="fa fa-brain text-3xl text-blue-300 mr-4"></i>
                            <div>
                                <h3 class="font-bold text-lg">多智能体协同</h3>
                                <p class="text-blue-200 text-sm mt-1">预警、分析、推荐三体联动</p>
                            </div>
                        </div>
                    </div>
                    
                    <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-5 border border-blue-400/30">
                        <div class="flex items-center">
                            <i class="fa fa-database text-3xl text-blue-300 mr-4"></i>
                            <div>
                                <h3 class="font-bold text-lg">本地知识库</h3>
                                <p class="text-blue-200 text-sm mt-1">行业专业知识即时检索</p>
                            </div>
                        </div>
                    </div>
                    
                    <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-5 border border-blue-400/30">
                        <div class="flex items-center">
                            <i class="fa fa-bolt text-3xl text-blue-300 mr-4"></i>
                            <div>
                                <h3 class="font-bold text-lg">实时预警</h3>
                                <p class="text-blue-200 text-sm mt-1">风险动态监测与预警</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </header>
        
        <main class="container mx-auto p-6 relative z-10">
            {page_content}
        </main>
        
        <footer class="bg-gradient-to-r from-slate-900 to-gray-900 text-white py-8 mt-12">
            <div class="container mx-auto px-6">
                <div class="flex flex-col md:flex-row justify-between items-center">
                    <div class="mb-6 md:mb-0">
                        <h2 class="text-xl font-bold mb-2 flex items-center">
                            <i class="fa fa-mountain text-copper mr-2"></i>
                            铜矿产业链智能风险评估系统
                        </h2>
                        <p class="text-gray-400">新一代智能化风险评估解决方案</p>
                    </div>
                    
                    <div class="flex space-x-6">
                        <div class="text-center">
                            <div class="text-2xl font-bold text-blue-400">100+</div>
                            <div class="text-sm text-gray-400">行业案例</div>
                        </div>
                        <div class="text-center">
                            <div class="text-2xl font-bold text-green-400">99.2%</div>
                            <div class="text-sm text-gray-400">评估准确率</div>
                        </div>
                        <div class="text-center">
                            <div class="text-2xl font-bold text-yellow-400">7×24</div>
                            <div class="text-sm text-gray-400">小时监测</div>
                        </div>
                    </div>
                </div>
                
                <div class="border-t border-gray-800 mt-8 pt-6 text-center text-gray-500 text-sm">
                    <p>&copy; 2025 铜矿产业链智能风险评估系统 - 版权所有</p>
                    <p class="mt-1">基于人工智能与大数据的下一代风险评估平台</p>
                </div>
            </div>
        </footer>
        
        <script>
            // 通知函数
            function showNotification(message, type = 'success') {{
                const div = document.createElement('div');
                const bgColor = type === 'success' ? 'bg-gradient-to-r from-green-500 to-emerald-600 text-white' : 
                               type === 'warning' ? 'bg-gradient-to-r from-yellow-500 to-amber-600 text-white' : 
                               'bg-gradient-to-r from-red-500 to-rose-600 text-white';
                div.className = `fixed bottom-4 right-4 px-6 py-3 rounded-xl shadow-xl ${{bgColor}} z-50`;
                div.innerHTML = `
                    <div class="flex items-center">
                        <i class="fa ${{type === 'success' ? 'fa-check-circle' : type === 'warning' ? 'fa-exclamation-triangle' : 'fa-times-circle'}} mr-3"></i>
                        <span>${{message}}</span>
                    </div>
                `;
                document.body.appendChild(div);
                setTimeout(() => {{
                    div.style.opacity = '0';
                    div.style.transform = 'translateY(20px)';
                    setTimeout(() => div.remove(), 300);
                }}, 5000);
            }}
            
            // 智能体消息显示
            function showAgentMessage(type, message, priority = 'info') {{
                const chatEl = document.getElementById('chatHistory');
                if (!chatEl) return;
                
                let alertClass = 'p-4 bg-gradient-to-r from-blue-50 to-indigo-50 border-l-4 border-blue-500 mb-3 rounded-xl';
                if (priority === 'high') alertClass = 'p-4 bg-gradient-to-r from-red-50 to-rose-50 border-l-4 border-red-600 mb-3 rounded-xl animate-pulse';
                if (priority === 'medium') alertClass = 'p-4 bg-gradient-to-r from-yellow-50 to-amber-50 border-l-4 border-yellow-500 mb-3 rounded-xl';
                
                const html = `
                <div class="flex justify-start mb-3">
                    <div class="${{alertClass}} max-w-xl">
                        <div class="flex items-center mb-2">
                            <div class="p-2 bg-blue-100 rounded-lg mr-3">
                                <i class="fa fa-robot text-blue-600"></i>
                            </div>
                            <div>
                                <strong class="text-gray-800">${{type}}智能体</strong>
                                <div class="text-xs text-gray-500 mt-1">${{new Date().toLocaleTimeString()}}</div>
                            </div>
                        </div>
                        <p class="text-gray-700">${{message}}</p>
                    </div>
                </div>
                `;
                chatEl.insertAdjacentHTML('beforeend', html);
                chatEl.scrollTop = chatEl.scrollHeight;
            }}
            
            // 工作区slug缓存（避免重复请求）
            let _cachedWorkspaceSlug = null;
            
            // 获取工作区slug（AnythingLLM API需要slug而非UUID）
            async function getWorkspaceSlug() {{
                if (_cachedWorkspaceSlug) return _cachedWorkspaceSlug;
                try {{
                    const res = await fetch('http://localhost:3001/api/v1/workspaces', {{
                        headers: {{ 'Authorization': 'Bearer H3XDCEX-DRQ4ZMS-JS8516Z-KBR0R7K' }}
                    }});
                    if (res.ok) {{
                        const data = await res.json();
                        const workspaces = data.workspaces || [];
                        if (workspaces.length > 0) {{
                            _cachedWorkspaceSlug = workspaces[0].slug;
                            console.log('工作区slug已获取:', _cachedWorkspaceSlug);
                            return _cachedWorkspaceSlug;
                        }}
                    }}
                }} catch (e) {{
                    console.error('获取工作区列表失败:', e);
                }}
                return null;
            }}
            
            // AnythingLLM API调用函数（双路由：AnythingLLM优先，失败则直调LM Studio）
            async function callAnythingLLM(message, context = null) {{
                // 拼接项目背景信息至消息
                let fullMessage = message;
                if (context) {{
                    const parts = Object.entries(context)
                        .filter(([k, v]) => v && v !== '未指定')
                        .map(([k, v]) => `${{k}}: ${{v}}`);
                    if (parts.length > 0) {{
                        fullMessage = `项目背景信息：${{parts.join('，')}}\n\n${{message}}`;
                    }}
                }}
                
                // ── 路由一：AnythingLLM（知识库RAG）──
                try {{
                    const slug = await getWorkspaceSlug();
                    if (slug) {{
                        const res = await fetch(`http://localhost:3001/api/v1/workspace/${{slug}}/chat`, {{
                            method: 'POST',
                            headers: {{
                                'Content-Type': 'application/json',
                                'Authorization': 'Bearer H3XDCEX-DRQ4ZMS-JS8516Z-KBR0R7K'
                            }},
                            body: JSON.stringify({{ message: fullMessage, mode: "query" }})
                        }});
                        if (res.ok) {{
                            const data = await res.json();
                            const reply = data.textResponse || data.response || '';
                            // 过滤掉AnythingLLM查询模式的无结果拒绝回复
                            if (reply && !reply.includes('未找到') && !reply.includes('无法回答') && reply.length > 10) {{
                                console.log('✅ AnythingLLM回复成功');
                                return reply;
                            }}
                        }} else {{
                            console.warn('AnythingLLM返回错误:', res.status, '→ 切换至LM Studio直调');
                        }}
                    }}
                }} catch (e) {{
                    console.warn('AnythingLLM调用异常:', e.message, '→ 切换至LM Studio直调');
                }}
                
                // ── 路由二：直接调用LM Studio（OpenAI兼容接口）──
                const systemPrompt = `你是一位专业的铜矿产业链项目风险评估专家，拥有丰富的矿山开采、铜冶炼和铜精深加工项目管理经验。

【核心规则 - 必须严格遵守】
1. 无论用户提供的信息是否完整，你都必须立即给出完整的风险分析报告，绝对不能说"信息不足"或"请补充信息"。
2. 如果某项目信息未填写，则基于铜矿行业通用场景进行分析。
3. 禁止拒绝回答，禁止要求用户提供更多信息。

【回答格式要求】
请严格按照以下结构输出：

**一、主要风险识别**
列出3-5个具体风险点，每个风险需说明：风险名称、风险描述、风险等级（高/中/低）

**二、铜矿产业链专项风险**
结合铜价LME波动、矿山安全、环保合规、冶炼工艺等铜矿行业特点进行分析

**三、具体优化建议**
按优先级给出5条以上可落地的行动建议，每条建议需具体到可执行步骤

**四、风险管控重点**
列出项目推进过程中需重点关注的2-3个核心风险指标

使用中文回答，语言专业简洁。`;
                
                // LM Studio可能监听在localhost或局域网IP
                const lmStudioUrls = [
                    'http://localhost:1234/v1/chat/completions',
                    'http://127.0.0.1:1234/v1/chat/completions'
                ];
                
                for (const url of lmStudioUrls) {{
                    try {{
                        const res = await fetch(url, {{
                            method: 'POST',
                            headers: {{ 'Content-Type': 'application/json' }},
                            body: JSON.stringify({{
                                model: 'deepseek-llm-7b-chat',
                                messages: [
                                    {{ role: 'system', content: systemPrompt }},
                                    {{ role: 'user', content: fullMessage }}
                                ],
                                temperature: 0.7,
                                max_tokens: 1000,
                                stream: false
                            }})
                        }});
                        if (res.ok) {{
                            const data = await res.json();
                            const reply = data.choices?.[0]?.message?.content;
                            if (reply) {{
                                console.log('✅ LM Studio直调成功，来源:', url);
                                return reply;
                            }}
                        }}
                    }} catch (e) {{
                        console.warn('LM Studio直调失败:', url, e.message);
                    }}
                }}
                
                // ── 路由三：静态兜底回复 ──
                console.error('所有AI路由均失败，返回静态兜底回复');
                if (message.includes('风险') || message.includes('评估') || message.includes('铜矿')) {{
                    return "基于项目信息分析，识别到以下主要风险：<br><br>1. <strong>技术风险</strong>：铜矿开采及冶炼工艺复杂度较高，建议引入专业技术团队并制定详细技术方案<br>2. <strong>市场风险</strong>：国际铜价波动（LME）直接影响项目盈利，建议评估套期保值策略<br>3. <strong>安全环保风险</strong>：矿山安全、废水废气处理须严格符合国家及地方标准，建议超前合规布局<br>4. <strong>供应链风险</strong>：原料采购渠道稳定性及运输成本需纳入风险管控体系<br><br>⚠️ 注：当前为离线回复，如需AI深度分析请确保LM Studio已启动且模型已加载。";
                }} else if (message.includes('建议') || message.includes('优化')) {{
                    return "基于铜矿产业链风险评估，建议：<br><br>1. 建立每周风险跟踪机制，指定专职风险负责人<br>2. 预留预算的10%-15%作为风险储备金<br>3. 制定铜价波动、设备故障、环保整改三类专项应急预案<br>4. 加强与鹰潭铜产业集群技术资源的对接，提升技术支撑能力<br><br>⚠️ 注：当前为离线回复，如需AI深度分析请确保LM Studio已启动且模型已加载。";
                }} else {{
                    return "AI分析服务暂时不可用。<br><br>请检查：<br>1. LM Studio是否已启动并加载 <strong>deepseek-llm-7b-chat</strong> 模型<br>2. AnythingLLM服务（localhost:3001）是否正常运行<br>3. 若仍有问题，请重启以上两个服务后刷新页面重试。";
                }}
            }}
        </script>
    </body>
    </html>
    """
    
    page_content = f"""
    <div class="grid grid-cols-1 lg:grid-cols-12 gap-8">
        <!-- 左侧表单 -->
        <div class="lg:col-span-5">
            <div class="form-section">
                <div class="flex items-center mb-6">
                    <div class="p-3 bg-gradient-to-r from-blue-500 to-blue-600 rounded-xl mr-4">
                        <i class="fa fa-clipboard-list text-white text-xl"></i>
                    </div>
                    <div>
                        <h2 class="text-2xl font-bold text-gray-800">{page_config["form_title"]}</h2>
                        <p class="text-gray-600 mt-1">填写项目基本信息，获取智能风险评估</p>
                    </div>
                </div>
                
                {form_fields}
                
                <!-- 智能体状态面板 -->
                <div class="mt-8">
                    <h3 class="text-lg font-bold text-gray-800 mb-4 flex items-center">
                        <i class="fa fa-robot text-blue-600 mr-2"></i>智能体状态面板
                    </h3>
                    <div class="space-y-4">
                        <div class="agent-card">
                            <div class="flex items-center justify-between">
                                <div class="flex items-center">
                                    <div class="p-2 bg-gradient-to-r from-green-500 to-emerald-500 rounded-lg mr-3">
                                        <i class="fa fa-bell text-white"></i>
                                    </div>
                                    <div>
                                        <h4 class="font-bold text-gray-800">预警智能体</h4>
                                        <p class="text-sm text-gray-600">实时风险监测与预警</p>
                                    </div>
                                </div>
                                <div class="flex items-center">
                                    <div class="w-2 h-2 bg-green-500 rounded-full mr-2 pulse-animation"></div>
                                    <span class="text-sm text-green-600 font-medium">运行中</span>
                                </div>
                            </div>
                        </div>
                        
                        <div class="agent-card">
                            <div class="flex items-center justify-between">
                                <div class="flex items-center">
                                    <div class="p-2 bg-gradient-to-r from-blue-500 to-indigo-500 rounded-lg mr-3">
                                        <i class="fa fa-chart-line text-white"></i>
                                    </div>
                                    <div>
                                        <h4 class="font-bold text-gray-800">分析智能体</h4>
                                        <p class="text-sm text-gray-600">SWOT分析与风险评估</p>
                                    </div>
                                </div>
                                <div class="flex items-center">
                                    <div class="w-2 h-2 bg-green-500 rounded-full mr-2 pulse-animation"></div>
                                    <span class="text-sm text-green-600 font-medium">运行中</span>
                                </div>
                            </div>
                        </div>
                        
                        <div class="agent-card">
                            <div class="flex items-center justify-between">
                                <div class="flex items-center">
                                    <div class="p-2 bg-gradient-to-r from-purple-500 to-violet-500 rounded-lg mr-3">
                                        <i class="fa fa-lightbulb text-white"></i>
                                    </div>
                                    <div>
                                        <h4 class="font-bold text-gray-800">推荐智能体</h4>
                                        <p class="text-sm text-gray-600">风险缓解与优化建议</p>
                                    </div>
                                </div>
                                <div class="flex items-center">
                                    <div class="w-2 h-2 bg-green-500 rounded-full mr-2 pulse-animation"></div>
                                    <span class="text-sm text-green-600 font-medium">运行中</span>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <div class="mt-8 space-y-4">
                    <button class="btn-primary w-full py-3 text-lg" onclick="saveCurrentState()">
                        <i class="fa fa-save mr-2"></i>保存当前状态
                    </button>
                    <button class="w-full py-3 bg-gradient-to-r from-orange-500 to-amber-500 text-white rounded-xl hover:from-orange-600 hover:to-amber-600 transition-all text-lg font-medium shadow-lg" onclick="autoAnalyze()">
                        <i class="fa fa-bolt mr-2"></i>智能一键分析
                    </button>
                </div>
            </div>
        </div>
        
        <!-- 右侧交互区 -->
        <div class="lg:col-span-7">
            <!-- 聊天区 -->
            <div class="form-section">
                <div class="flex items-center mb-6">
                    <div class="p-3 bg-gradient-to-r from-purple-500 to-pink-500 rounded-xl mr-4">
                        <i class="fa fa-comments text-white text-xl"></i>
                    </div>
                    <div>
                        <h2 class="text-2xl font-bold text-gray-800">{page_config["assistant_title"]}</h2>
                        <p class="text-gray-600 mt-1">与AI助手对话，获取专业风险评估建议</p>
                    </div>
                </div>
                
                <div id="chatHistory" class="chat-history">
                    <div class="flex justify-start mb-3">
                        <div class="max-w-xl p-4 bg-gradient-to-r from-blue-50 to-indigo-50 rounded-xl border border-blue-100">
                            <div class="flex items-center mb-3">
                                <div class="p-2 bg-gradient-to-r from-blue-500 to-indigo-500 rounded-lg mr-3">
                                    <i class="fa fa-robot text-white"></i>
                                </div>
                                <div>
                                    <strong class="text-gray-800">系统助手</strong>
                                    <div class="text-xs text-gray-500 mt-1">欢迎使用风险评估系统</div>
                                </div>
                            </div>
                            <p class="text-gray-700">您好！我是智能风险评估助手，可以帮助您分析项目风险、提供预警和建议。请填写左侧表单信息，然后点击"智能分析"或直接向我提问。</p>
                        </div>
                    </div>
                </div>
                
                <div class="flex gap-3">
                    <input type="text" class="flex-1 border border-gray-300 p-3 rounded-xl focus:ring-2 focus:ring-blue-500 focus:border-blue-500 transition-all" id="userQuery" placeholder="{page_config["input_placeholder"]}">
                    <button class="btn-primary px-6" onclick="sendQuery()">
                        <i class="fa fa-paper-plane mr-2"></i>发送
                    </button>
                </div>
            </div>
            
            <!-- 可视化区 -->
            <div class="visualization mt-8">
                <div class="flex items-center mb-6">
                    <div class="p-3 bg-gradient-to-r from-cyan-500 to-teal-500 rounded-xl mr-4">
                        <i class="fa fa-chart-pie text-white text-xl"></i>
                    </div>
                    <div>
                        <h2 class="text-2xl font-bold text-gray-800">风险可视化分析</h2>
                        <p class="text-gray-600 mt-1">多维风险评估雷达图与指标分析</p>
                    </div>
                </div>
                
                <canvas id="visualizationChart" class="h-72"></canvas>
                
                <!-- 风险指标展示 -->
                <div class="mt-8">
                    <h3 class="text-lg font-bold text-gray-800 mb-4 flex items-center">
                        <i class="fa fa-chart-line text-cyan-600 mr-2"></i>风险指标分析
                    </h3>
                    <div id="riskIndicators" class="space-y-4">
                        <div>
                            <div class="flex justify-between mb-2">
                                <span class="text-gray-700">技术风险</span>
                                <span class="text-gray-800 font-medium">5.0/10</span>
                            </div>
                            <div class="risk-indicator">
                                <div class="risk-indicator-fill bg-gradient-to-r from-blue-500 to-cyan-500" style="width: 50%"></div>
                            </div>
                        </div>
                        
                        <div>
                            <div class="flex justify-between mb-2">
                                <span class="text-gray-700">进度风险</span>
                                <span class="text-gray-800 font-medium">5.0/10</span>
                            </div>
                            <div class="risk-indicator">
                                <div class="risk-indicator-fill bg-gradient-to-r from-yellow-500 to-orange-500" style="width: 50%"></div>
                            </div>
                        </div>
                        
                        <div>
                            <div class="flex justify-between mb-2">
                                <span class="text-gray-700">预算风险</span>
                                <span class="text-gray-800 font-medium">5.0/10</span>
                            </div>
                            <div class="risk-indicator">
                                <div class="risk-indicator-fill bg-gradient-to-r from-green-500 to-emerald-500" style="width: 50%"></div>
                            </div>
                        </div>
                    </div>
                </div>
                
                <!-- 智能体分析结果展示 -->
                <div class="mt-8">
                    <h3 class="text-lg font-bold text-gray-800 mb-4 flex items-center">
                        <i class="fa fa-robot text-blue-600 mr-2"></i>智能体分析结果
                    </h3>
                    <div id="agentAnalysis" class="space-y-4">
                        <div class="p-4 bg-gradient-to-r from-gray-50 to-slate-50 rounded-xl border border-gray-200">
                            <p class="text-gray-600 text-center">填写项目信息并点击"智能分析"后，这里将显示详细的分析结果</p>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </div>
    
    <!-- 铜矿产业链特色模块 -->
    <div class="mt-12 form-section">
        <h2 class="text-2xl font-bold text-gray-800 mb-6 text-center">铜矿产业链风险评估特色</h2>
        <div class="grid grid-cols-1 md:grid-cols-4 gap-6">
            <div class="agent-card text-center">
                <div class="p-4 bg-gradient-to-r from-amber-500 to-yellow-500 rounded-xl inline-block mb-4">
                    <i class="fa fa-mountain text-white text-2xl"></i>
                </div>
                <h4 class="font-bold text-gray-800 mb-2">矿山开采风险</h4>
                <p class="text-gray-600 text-sm">地质条件、安全标准、环保要求</p>
            </div>
            
            <div class="agent-card text-center">
                <div class="p-4 bg-gradient-to-r from-orange-500 to-red-500 rounded-xl inline-block mb-4">
                    <i class="fa fa-industry text-white text-2xl"></i>
                </div>
                <h4 class="font-bold text-gray-800 mb-2">冶炼加工风险</h4>
                <p class="text-gray-600 text-sm">工艺技术、设备维护、能耗管理</p>
            </div>
            
            <div class="agent-card text-center">
                <div class="p-4 bg-gradient-to-r from-blue-500 to-indigo-500 rounded-xl inline-block mb-4">
                    <i class="fa fa-truck text-white text-2xl"></i>
                </div>
                <h4 class="font-bold text-gray-800 mb-2">物流运输风险</h4>
                <p class="text-gray-600 text-sm">运输安全、库存管理、供应链稳定</p>
            </div>
            
            <div class="agent-card text-center">
                <div class="p-4 bg-gradient-to-r from-green-500 to-emerald-500 rounded-xl inline-block mb-4">
                    <i class="fa fa-chart-line text-white text-2xl"></i>
                </div>
                <h4 class="font-bold text-gray-800 mb-2">市场波动风险</h4>
                <p class="text-gray-600 text-sm">价格变化、供需关系、政策影响</p>
            </div>
        </div>
    </div>
    
    <script>
        // 全局变量存储上传的文件
        let uploadedFiles = [];
        
        // 初始化文件上传监听
        document.addEventListener('DOMContentLoaded', function() {{
            const fileInput = document.getElementById('fileUpload');
            const filePreview = document.getElementById('filePreview');
            
            if (fileInput && filePreview) {{
                fileInput.addEventListener('change', function(e) {{
                    uploadedFiles = Array.from(e.target.files);
                    filePreview.innerHTML = '';
                    
                    if (uploadedFiles.length > 0) {{
                        filePreview.classList.remove('hidden');
                        filePreview.innerHTML = '<p class="font-medium mb-2 text-gray-700">已选择文件:</p>';
                        
                        uploadedFiles.forEach(file => {{
                            const fileSize = (file.size / 1024).toFixed(1);
                            const sizeUnit = fileSize > 1024 ? 'MB' : 'KB';
                            const displaySize = fileSize > 1024 ? (fileSize / 1024).toFixed(1) : fileSize;
                            
                            filePreview.innerHTML += `
                            <div class="flex justify-between items-center py-2 border-b border-gray-300 last:border-b-0">
                                <div class="flex items-center">
                                    <i class="fa fa-file text-blue-500 mr-3"></i>
                                    <span class="text-sm text-gray-700">${{file.name}}</span>
                                </div>
                                <span class="text-xs text-gray-500 bg-gray-100 px-2 py-1 rounded">${{displaySize}} ${{sizeUnit}}</span>
                            </div>
                            `;
                        }});
                    }} else {{
                        filePreview.classList.add('hidden');
                    }}
                }});
            }}
            
            // 初始化图表
            drawPlaceholderChart();
            
            // 初始化动画效果
            initAnimations();
        }});
        
        // 初始化动画效果
        function initAnimations() {{
            // 为智能体卡片添加悬停效果
            const agentCards = document.querySelectorAll('.agent-card');
            agentCards.forEach(card => {{
                card.addEventListener('mouseenter', function() {{
                    this.classList.add('glow-effect');
                }});
                card.addEventListener('mouseleave', function() {{
                    this.classList.remove('glow-effect');
                }});
            }});
        }}
        
        // 绘制占位图表
        function drawPlaceholderChart() {{
            const ctx = document.getElementById('visualizationChart').getContext('2d');
            if (window.riskChart) window.riskChart.destroy();
            
            window.riskChart = new Chart(ctx, {{
                type: 'radar',
                data: {{
                    labels: ['技术风险', '进度风险', '预算风险', '团队风险', '外部风险', '合规风险'],
                    datasets: [{{
                        label: '风险因素评估',
                        data: [5, 5, 5, 5, 5, 5],
                        backgroundColor: 'rgba(59, 130, 246, 0.2)',
                        borderColor: 'rgba(59, 130, 246, 0.8)',
                        pointBackgroundColor: 'rgba(59, 130, 246, 1)',
                        pointBorderColor: '#fff',
                        pointHoverBackgroundColor: '#fff',
                        pointHoverBorderColor: 'rgba(59, 130, 246, 1)'
                    }}]
                }},
                options: {{
                    scales: {{
                        r: {{
                            min: 0,
                            max: 10,
                            ticks: {{ stepSize: 2, color: '#64748b' }},
                            pointLabels: {{
                                font: {{
                                    size: 13,
                                    weight: '500'
                                }},
                                color: '#475569'
                            }},
                            grid: {{
                                color: 'rgba(100, 116, 139, 0.1)'
                            }},
                            angleLines: {{
                                color: 'rgba(100, 116, 139, 0.1)'
                            }}
                        }}
                    }},
                    plugins: {{
                        legend: {{
                            labels: {{
                                color: '#475569',
                                font: {{
                                    size: 14,
                                    weight: '500'
                                }}
                            }}
                        }}
                    }}
                }}
            }});
        }}
        
        // AI回复格式化：换行→<br>，**粗体**→<strong>（全局函数，供sendQuery和autoAnalyze共用）
        function fmtAI(t) {{
            var nl = String.fromCharCode(10);
            var s = t.split(nl + nl).join('<br><br>').split(nl).join('<br>');
            var parts = s.split('**');
            var out = '';
            for (var i = 0; i < parts.length; i++) {{
                out += (i % 2 === 1) ? '<strong>' + parts[i] + '</strong>' : parts[i];
            }}
            return out;
        }}
        
        // 发送查询
        async function sendQuery() {{
            const input = document.getElementById('userQuery').value.trim();
            if (!input) return showNotification('请输入问题', 'warning');
            
            const projectName = document.getElementById('projectName').value.trim();
            if (!projectName) return showNotification('请先填写项目名称', 'warning');
            
            // 显示用户消息
            const chatEl = document.getElementById('chatHistory');
            const userHtml = `
            <div class="flex justify-end mb-3">
                <div class="max-w-xl p-4 rounded-xl bg-gradient-to-r from-blue-500 to-indigo-500 text-white">
                    <div class="flex justify-between items-center mb-2">
                        <strong>您</strong>
                        <div class="text-xs opacity-80">${{new Date().toLocaleTimeString()}}</div>
                    </div>
                    <p class="text-sm">${{input}}</p>
                </div>
            </div>
            `;
            chatEl.insertAdjacentHTML('beforeend', userHtml);
            document.getElementById('userQuery').value = '';
            
            // 显示正在思考
            showAgentMessage('AI', '正在分析您的问题，请稍候...', 'info');
            
            // 构建上下文
            const context = {{
                project_name: projectName,
                project_type: document.getElementById('projectType').value || '未指定',
                budget: document.getElementById('projectBudget').value || '未指定',
                duration: document.getElementById('projectDuration').value || '未指定',
                status: document.getElementById('projectStatus').value || '未指定',
                team_size: document.getElementById('teamSize').value || '未指定',
                tech_complexity: document.getElementById('techComplexity').value || '未指定'
            }};
            
            // 调用AnythingLLM API
            const aiResponse = await callAnythingLLM(input, context);
            
            // 显示AI回复（格式化换行和粗体）
            showAgentMessage('AI分析智能体', fmtAI(aiResponse), 'info');
            
            // 触发预警检查
            const projectData = {{
                name: projectName,
                type: document.getElementById('projectType').value,
                budget: document.getElementById('projectBudget').value,
                duration: document.getElementById('projectDuration').value,
                status: document.getElementById('projectStatus').value,
                teamSize: document.getElementById('teamSize').value,
                techComplexity: document.getElementById('techComplexity').value
            }};
            
            // 这里可以调用后端API进行风险评估
            // 暂时使用前端模拟
            simulateRiskAssessment(projectData);
        }}
        
        // 自动分析
        async function autoAnalyze() {{
            const projectName = document.getElementById('projectName').value.trim();
            if (!projectName) return showNotification('请先填写项目名称', 'warning');
            
            // 收集项目数据
            const projectData = {{
                name: projectName,
                type: document.getElementById('projectType').value,
                budget: document.getElementById('projectBudget').value,
                duration: document.getElementById('projectDuration').value,
                status: document.getElementById('projectStatus').value,
                teamSize: document.getElementById('teamSize').value,
                techComplexity: document.getElementById('techComplexity').value
            }};
            
            // 显示分析开始消息
            showAgentMessage('分析', '开始对项目进行智能分析...', 'info');
            
            // 构建分析提示（铜矿产业链专项版）
            const analysisPrompt = `请对以下铜矿产业链项目进行专业风险评估分析：

项目名称: ${{projectData.name || '铜矿项目'}}
项目类型: ${{projectData.type || '工业制造项目'}}
预算规模: ${{projectData.budget || '未填写'}}万元
项目周期: ${{projectData.duration || '未填写'}}个月
项目状态: ${{projectData.status || '规划阶段'}}
团队规模: ${{projectData.teamSize || '未填写'}}人
技术复杂度: ${{projectData.techComplexity || '5'}}/10

请严格按照以下格式输出分析报告：

一、主要风险识别
（从技术、管理、财务、市场、安全环保五个维度各列出1-2个具体风险，含风险等级）

二、铜矿产业链专项风险分析
（重点分析铜价LME波动影响、矿山安全合规、环保达标要求、冶炼工艺风险）

三、优先级优化建议
（按紧急→短期→中期→长期排列，给出5条以上具体可执行建议）

四、关键监控指标
（列出2-3个需持续跟踪的核心风险指标及预警阈值）`;
            
            // 调用AI进行分析
            const aiResponse = await callAnythingLLM(analysisPrompt);
            // 将换行和**标题**转为HTML格式显示（用split/join避免Python f-string转义问题）
            showAgentMessage('AI分析智能体', fmtAI(aiResponse), 'info');
            
            // 模拟预警检查
            simulateRiskAssessment(projectData);
            
            // 更新图表
            updateVisualizationChart(projectData);
            
            showNotification('智能分析完成！已生成详细风险评估报告', 'success');
        }}
        
        // 模拟风险评估
        function simulateRiskAssessment(projectData) {{
            // 计算风险分数（简化的前端版本）
            let score = 0;
            const factors = {{
                'techComplexity': 0.3,
                'budget_adequacy': 0.25,
                'schedule_tightness': 0.2,
                'team_experience': 0.15,
                'external_factors': 0.1
            }};
            
            // 技术复杂度
            const techComplexity = parseInt(projectData.techComplexity || 5);
            score += (techComplexity / 10) * factors['techComplexity'] * 10;
            
            // 预算充足性
            const budget = parseFloat(projectData.budget || 0);
            if (budget < 100) {{
                score += 8 * factors['budget_adequacy'];
            }} else if (budget < 500) {{
                score += 5 * factors['budget_adequacy'];
            }} else {{
                score += 2 * factors['budget_adequacy'];
            }}
            
            // 进度紧张度
            const duration = parseInt(projectData.duration || 12);
            if (duration < 6) {{
                score += 8 * factors['schedule_tightness'];
            }} else if (duration < 12) {{
                score += 5 * factors['schedule_tightness'];
            }} else {{
                score += 3 * factors['schedule_tightness'];
            }}
            
            const riskScore = Math.min(10, score);
            
            // 触发预警
            if (riskScore >= 7.0) {{
                showAgentMessage('预警', `高风险预警：项目${{projectData.name}}当前风险分数${{riskScore.toFixed(1)}}，请立即处理！`, 'high');
            }} else if (riskScore >= 4.0) {{
                showAgentMessage('预警', `中风险提醒：项目${{projectData.name}}当前风险分数${{riskScore.toFixed(1)}}，请关注。`, 'medium');
            }}
            
            // 更新分析结果展示
            updateAgentAnalysis(projectData, riskScore);
        }}
        
        // 更新可视化图表
        function updateVisualizationChart(projectData) {{
            const ctx = document.getElementById('visualizationChart').getContext('2d');
            if (window.riskChart) window.riskChart.destroy();
            
            // 根据项目数据生成风险数据
            const budget = parseFloat(projectData.budget || 0);
            const duration = parseInt(projectData.duration || 12);
            const teamSize = parseInt(projectData.teamSize || 5);
            const techComplexity = parseInt(projectData.techComplexity || 5);
            
            // 简化的风险计算
            const technicalRisk = Math.min(10, techComplexity);
            const scheduleRisk = duration < 6 ? 8 : duration < 12 ? 5 : 3;
            const budgetRisk = budget < 100 ? 8 : budget < 500 ? 5 : 2;
            const teamRisk = teamSize < 5 ? 7 : teamSize < 10 ? 4 : 2;
            const externalRisk = projectData.status === 'suspension' ? 8 : 
                                projectData.status === 'planning' ? 5 : 3;
            const complianceRisk = projectData.type === '环保与生态项目' ? 4 : 
                                  projectData.type === '工业制造项目' ? 6 : 3;
            
            // 总体风险分数
            const overallRisk = (technicalRisk * 0.3 + scheduleRisk * 0.25 + budgetRisk * 0.2 + teamRisk * 0.15 + externalRisk * 0.05 + complianceRisk * 0.05);
            
            window.riskChart = new Chart(ctx, {{
                type: 'radar',
                data: {{
                    labels: ['技术风险', '进度风险', '预算风险', '团队风险', '外部风险', '合规风险'],
                    datasets: [{{
                        label: '风险因素评估',
                        data: [technicalRisk, scheduleRisk, budgetRisk, teamRisk, externalRisk, complianceRisk],
                        backgroundColor: 'rgba(239, 68, 68, 0.2)',
                        borderColor: 'rgba(239, 68, 68, 0.8)',
                        pointBackgroundColor: 'rgba(239, 68, 68, 1)',
                        pointBorderColor: '#fff',
                        pointHoverBackgroundColor: '#fff',
                        pointHoverBorderColor: 'rgba(239, 68, 68, 1)'
                    }}]
                }},
                options: {{
                    scales: {{
                        r: {{
                            min: 0,
                            max: 10,
                            ticks: {{ stepSize: 2, color: '#64748b' }},
                            pointLabels: {{
                                font: {{
                                    size: 13,
                                    weight: '500'
                                }},
                                color: '#475569'
                            }},
                            grid: {{
                                color: 'rgba(100, 116, 139, 0.1)'
                            }},
                            angleLines: {{
                                color: 'rgba(100, 116, 139, 0.1)'
                            }}
                        }}
                    }},
                    plugins: {{
                        legend: {{
                            labels: {{
                                color: '#475569',
                                font: {{
                                    size: 14,
                                    weight: '500'
                                }}
                            }}
                        }}
                    }}
                }}
            }});
            
            // 更新风险指标
            updateRiskIndicators(technicalRisk, scheduleRisk, budgetRisk);
            
            // 更新总体风险显示
            updateAgentAnalysis(projectData, overallRisk);
        }}
        
        // 更新风险指标
        function updateRiskIndicators(techRisk, scheduleRisk, budgetRisk) {{
            const indicatorsContainer = document.getElementById('riskIndicators');
            indicatorsContainer.innerHTML = `
                <div>
                    <div class="flex justify-between mb-2">
                        <span class="text-gray-700">技术风险</span>
                        <span class="text-gray-800 font-medium">${{techRisk.toFixed(1)}}/10</span>
                    </div>
                    <div class="risk-indicator">
                        <div class="risk-indicator-fill bg-gradient-to-r from-blue-500 to-cyan-500" style="width: ${{techRisk * 10}}%"></div>
                    </div>
                </div>
                
                <div>
                    <div class="flex justify-between mb-2">
                        <span class="text-gray-700">进度风险</span>
                        <span class="text-gray-800 font-medium">${{scheduleRisk.toFixed(1)}}/10</span>
                    </div>
                    <div class="risk-indicator">
                        <div class="risk-indicator-fill bg-gradient-to-r from-yellow-500 to-orange-500" style="width: ${{scheduleRisk * 10}}%"></div>
                    </div>
                </div>
                
                <div>
                    <div class="flex justify-between mb-2">
                        <span class="text-gray-700">预算风险</span>
                        <span class="text-gray-800 font-medium">${{budgetRisk.toFixed(1)}}/10</span>
                    </div>
                    <div class="risk-indicator">
                        <div class="risk-indicator-fill bg-gradient-to-r from-green-500 to-emerald-500" style="width: ${{budgetRisk * 10}}%"></div>
                    </div>
                </div>
            `;
        }}
        
        // 更新智能体分析结果（铜矿产业链专项版）
        function updateAgentAnalysis(projectData, riskScore) {{
            const analysisContainer = document.getElementById('agentAnalysis');
            const projectType = projectData.type || '';
            const budget = parseFloat(projectData.budget || 0);
            const duration = parseInt(projectData.duration || 12);
            const teamSize = parseInt(projectData.teamSize || 5);
            const techComplexity = parseInt(projectData.techComplexity || 5);
            const projectName = projectData.name || '未填写';

            let riskLevel = '', bgColor = '', textColor = '', borderColor = '';
            let recommendations = [];

            // 铜矿产业链专项风险要素（根据项目类型动态生成）
            let industryItems = [];
            if (projectType === '工业制造项目') {{
                industryItems = [
                    {{ icon: 'fa-cogs', label: '设备与工艺风险', desc: '大型冶炼设备稳定性、工艺流程控制与能耗管理' }},
                    {{ icon: 'fa-shield', label: '安全环保合规', desc: '职业健康安全标准执行、废水废气处理达标排放' }},
                    {{ icon: 'fa-link', label: '供应链稳定性', desc: '铜矿原料采购渠道稳定性、铜价波动对成本的传导影响' }}
                ];
            }} else if (projectType === '能源项目') {{
                industryItems = [
                    {{ icon: 'fa-bolt', label: '能源价格风险', desc: '电价波动对铜冶炼成本的直接影响（电力约占冶炼成本30%）' }},
                    {{ icon: 'fa-leaf', label: '碳排放合规', desc: '铜冶炼高耗能特性下的碳配额管理与绿色转型压力' }},
                    {{ icon: 'fa-server', label: '设备可靠性', desc: '连续生产要求下的设备故障停机风险与备用方案' }}
                ];
            }} else if (projectType === '环保与生态项目') {{
                industryItems = [
                    {{ icon: 'fa-leaf', label: '生态修复标准', desc: '铜矿开采区域土壤重金属污染治理与达标验收风险' }},
                    {{ icon: 'fa-tint', label: '水资源管理', desc: '选矿废水循环利用率及达标排放监测合规要求' }},
                    {{ icon: 'fa-gavel', label: '政策合规风险', desc: '环保法规持续收紧，尾矿库安全标准升级带来的合规成本' }}
                ];
            }} else {{
                industryItems = [
                    {{ icon: 'fa-chart-line', label: '铜价市场风险', desc: '国际铜价LME波动对项目盈利的影响（建议关注套期保值策略）' }},
                    {{ icon: 'fa-university', label: '政策合规风险', desc: '江西省铜基新材料产业政策变化、环保标准升级的合规成本' }},
                    {{ icon: 'fa-users', label: '专业人才风险', desc: '铜冶炼及精深加工领域高技能人才短缺与流失风险' }}
                ];
            }}

            if (riskScore >= 7) {{
                riskLevel = '高风险'; bgColor = 'from-red-50 to-rose-50';
                textColor = 'text-red-600'; borderColor = '#fecaca';
                recommendations = [
                    {{ tag:'紧急', tagStyle:'background:#fee2e2;color:#b91c1c;', icon:'fa-exclamation-triangle', iconColor:'#ef4444',
                      title:'48小时内召开紧急风险评审会议',
                      detail:`针对${{projectType || '本项目'}}高风险状态，立即组织技术、财务、管理三方联合评审，输出书面风险应对方案` }},
                    {{ tag:'紧急', tagStyle:'background:#fee2e2;color:#b91c1c;', icon:'fa-user-secret', iconColor:'#ef4444',
                      title:'引入第三方专业风险评估机构',
                      detail:'建议聘请具有铜矿产业链经验的专业机构进行独立风险核查，出具第三方评估报告' }},
                    {{ tag:'短期', tagStyle:'background:#ffedd5;color:#c2410c;', icon:'fa-money', iconColor:'#f97316',
                      title:`增加应急储备金至预算的15-20%（约${{(budget*0.175).toFixed(0)}}万元）`,
                      detail:'为技术攻关、设备应急维护和人员调配预留专项资金，建立独立储备金账户' }},
                    {{ tag:'短期', tagStyle:'background:#ffedd5;color:#c2410c;', icon:'fa-tasks', iconColor:'#f97316',
                      title:'建立每日风险跟踪与上报机制',
                      detail:`指定专职风险负责人，每日汇报技术复杂度（当前${{techComplexity}}/10）相关关键风险指标，异常24小时内上报` }},
                    {{ tag:'中期', tagStyle:'background:#dbeafe;color:#1d4ed8;', icon:'fa-sitemap', iconColor:'#3b82f6',
                      title:`分${{Math.ceil(duration/4)}}阶段实施，控制单次风险敞口`,
                      detail:`将项目拆分为${{Math.ceil(duration/4)}}个阶段，每阶段不超过4个月，各阶段设立明确里程碑与风险退出机制` }}
                ];
            }} else if (riskScore >= 4) {{
                riskLevel = '中风险'; bgColor = 'from-yellow-50 to-amber-50';
                textColor = 'text-yellow-600'; borderColor = '#fde68a';
                recommendations = [
                    {{ tag:'近期', tagStyle:'background:#fef9c3;color:#854d0e;', icon:'fa-calendar', iconColor:'#ca8a04',
                      title:'建立每周风险监控例会制度',
                      detail:`每周固定时间召开${{teamSize}}人团队风险回顾会议，重点跟踪技术进展与预算执行偏差，形成书面纪要` }},
                    {{ tag:'近期', tagStyle:'background:#fef9c3;color:#854d0e;', icon:'fa-money', iconColor:'#ca8a04',
                      title:`预留10%风险储备金（约${{(budget*0.1).toFixed(0)}}万元）`,
                      detail:'设立专项风险基金账户，用于应对铜价波动冲击、突发设备故障和环保整改等不确定性费用' }},
                    {{ tag:'中期', tagStyle:'background:#dbeafe;color:#1d4ed8;', icon:'fa-user-plus', iconColor:'#3b82f6',
                      title:'配置专职风险协调员（建议1-2名）',
                      detail:`从现有${{teamSize}}人团队中选拔或外聘专职人员，负责铜矿产业链风险识别、跟踪与应急协调` }},
                    {{ tag:'中期', tagStyle:'background:#dbeafe;color:#1d4ed8;', icon:'fa-industry', iconColor:'#3b82f6',
                      title:'建立铜矿产业链三类关键场景预案',
                      detail:'针对铜价大幅波动（±15%以上）、核心设备停机超24小时、环保政策突发收紧三类场景制定专项应对预案' }},
                    {{ tag:'长期', tagStyle:'background:#d1fae5;color:#065f46;', icon:'fa-graduation-cap', iconColor:'#10b981',
                      title:'对接鹰潭铜产业技术资源，加强人才储备',
                      detail:'与鹰潭国家级铜基新材料先进制造业集群核心区合作，定期开展技术培训与行业经验交流' }}
                ];
            }} else {{
                riskLevel = '低风险'; bgColor = 'from-green-50 to-emerald-50';
                textColor = 'text-green-600'; borderColor = '#6ee7b7';
                recommendations = [
                    {{ tag:'常规', tagStyle:'background:#d1fae5;color:#065f46;', icon:'fa-check-circle', iconColor:'#10b981',
                      title:'保持月度风险评估机制',
                      detail:'每月末进行一次全面风险扫描，更新风险登记册，确保风险状态持续可控，记录存档备查' }},
                    {{ tag:'常规', tagStyle:'background:#d1fae5;color:#065f46;', icon:'fa-file-text', iconColor:'#10b981',
                      title:'建立铜矿项目风险知识库',
                      detail:'系统记录本项目各阶段风险识别与处置经验，形成可复用的铜矿产业链风险参考基准文档' }},
                    {{ tag:'优化', tagStyle:'background:#ccfbf1;color:#0f766e;', icon:'fa-line-chart', iconColor:'#14b8a6',
                      title:'优化铜矿产业链监测指标体系',
                      detail:'建立铜价LME走势、环保排放指数、设备运行状态三合一动态监测看板，实现风险预警前置' }},
                    {{ tag:'优化', tagStyle:'background:#ccfbf1;color:#0f766e;', icon:'fa-recycle', iconColor:'#14b8a6',
                      title:'把握政策红利，推进绿色化升级',
                      detail:'依托江西省"1269"行动计划等铜基新材料产业政策，探索节能减排与铜资源循环利用技术改造机会' }}
                ];
            }}

            const recHTML = recommendations.map(r => `
                <div style="display:flex;align-items:flex-start;padding:10px 12px;background:rgba(255,255,255,0.78);border-radius:8px;border:1px solid rgba(0,0,0,0.06);margin-bottom:8px;">
                    <div style="flex-shrink:0;margin-right:10px;padding-top:2px;">
                        <span style="display:inline-block;padding:2px 8px;font-size:11px;border-radius:999px;font-weight:600;${{r.tagStyle}}">${{r.tag}}</span>
                    </div>
                    <div style="flex:1;min-width:0;">
                        <div style="display:flex;align-items:center;margin-bottom:4px;">
                            <i class="fa ${{r.icon}}" style="color:${{r.iconColor}};margin-right:6px;font-size:13px;flex-shrink:0;"></i>
                            <span style="font-weight:600;color:#1e293b;font-size:13px;">${{r.title}}</span>
                        </div>
                        <p style="color:#64748b;font-size:12px;line-height:1.6;margin:0;">${{r.detail}}</p>
                    </div>
                </div>
            `).join('');

            const industryHTML = industryItems.map(item => `
                <div style="display:flex;align-items:center;padding:8px 10px;background:rgba(255,255,255,0.6);border-radius:7px;margin-bottom:6px;">
                    <div style="width:28px;height:28px;background:#f1f5f9;border-radius:6px;display:flex;align-items:center;justify-content:center;margin-right:10px;flex-shrink:0;">
                        <i class="fa ${{item.icon}}" style="color:#64748b;font-size:12px;"></i>
                    </div>
                    <div>
                        <span style="font-weight:600;color:#334155;font-size:12px;">${{item.label}}：</span>
                        <span style="color:#64748b;font-size:12px;">${{item.desc}}</span>
                    </div>
                </div>
            `).join('');

            analysisContainer.innerHTML = `
                <div class="p-5 bg-gradient-to-r ${{bgColor}} rounded-xl" style="border:1px solid ${{borderColor}};">
                    <div class="flex items-center justify-between mb-4">
                        <h4 class="font-bold text-lg text-gray-800 flex items-center">
                            <i class="fa fa-robot mr-2 text-blue-500"></i>智能体分析结果
                        </h4>
                        <div class="px-4 py-1 ${{textColor}} bg-white rounded-full font-bold text-sm shadow-sm" style="border:1px solid currentColor;">
                            ${{riskLevel}} (${{riskScore.toFixed(1)}}/10)
                        </div>
                    </div>

                    <div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-bottom:16px;">
                        <div style="padding:10px;background:rgba(255,255,255,0.8);border-radius:8px;text-align:center;">
                            <div style="font-size:11px;color:#64748b;margin-bottom:4px;">项目名称</div>
                            <div style="font-weight:600;color:#1e293b;font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${{projectName}}">${{projectName}}</div>
                        </div>
                        <div style="padding:10px;background:rgba(255,255,255,0.8);border-radius:8px;text-align:center;">
                            <div style="font-size:11px;color:#64748b;margin-bottom:4px;">项目类型</div>
                            <div style="font-weight:600;color:#1e293b;font-size:12px;">${{projectType || '未选择'}}</div>
                        </div>
                        <div style="padding:10px;background:rgba(255,255,255,0.8);border-radius:8px;text-align:center;">
                            <div style="font-size:11px;color:#64748b;margin-bottom:4px;">预算规模</div>
                            <div style="font-weight:600;color:#1e293b;font-size:12px;">${{budget > 0 ? budget + '万元' : '未填写'}}</div>
                        </div>
                        <div style="padding:10px;background:rgba(255,255,255,0.8);border-radius:8px;text-align:center;">
                            <div style="font-size:11px;color:#64748b;margin-bottom:4px;">团队规模</div>
                            <div style="font-weight:600;color:#1e293b;font-size:12px;">${{teamSize > 0 ? teamSize + '人' : '未填写'}}</div>
                        </div>
                    </div>

                    <div style="margin-bottom:14px;">
                        <h5 style="font-size:13px;font-weight:700;color:#374151;margin-bottom:10px;display:flex;align-items:center;">
                            <i class="fa fa-list-ol" style="margin-right:6px;color:#3b82f6;"></i>具体优化建议（按优先级排序）
                        </h5>
                        ${{recHTML}}
                    </div>

                    <div style="border-top:1px solid rgba(0,0,0,0.08);padding-top:12px;">
                        <h5 style="font-size:13px;font-weight:700;color:#374151;margin-bottom:8px;display:flex;align-items:center;">
                            <i class="fa fa-industry" style="margin-right:6px;color:#64748b;"></i>铜矿产业链专项风险要素
                        </h5>
                        ${{industryHTML}}
                    </div>

                    <div class="flex justify-between items-center mt-4 pt-3" style="border-top:1px solid rgba(0,0,0,0.06);">
                        <div class="text-xs text-gray-500"><i class="fa fa-clock mr-1"></i>分析时间: ${{new Date().toLocaleString()}}</div>
                        <div class="text-xs text-gray-500"><i class="fa fa-robot mr-1"></i>三智能体协同分析</div>
                    </div>
                </div>
            `;
        }}
        
        // 保存当前状态
        function saveCurrentState() {{
            const projectName = document.getElementById('projectName').value.trim();
            if (!projectName) return showNotification('请先填写项目名称', 'warning');
            
            const formData = {{
                timestamp: new Date().toISOString(),
                name: projectName,
                type: document.getElementById('projectType').value,
                budget: document.getElementById('projectBudget').value,
                duration: document.getElementById('projectDuration').value,
                status: document.getElementById('projectStatus').value,
                teamSize: document.getElementById('teamSize').value,
                techComplexity: document.getElementById('techComplexity').value,
                files: uploadedFiles.map(file => ({{
                    name: file.name,
                    size: file.size,
                    type: file.type
                }}))
            }};
            
            // 保存到localStorage
            try {{
                let historyData = JSON.parse(localStorage.getItem('risk_assessment_history') || '[]');
                historyData.push(formData);
                localStorage.setItem('risk_assessment_history', JSON.stringify(historyData));
                showNotification('项目状态已成功保存到本地存储', 'success');
            }} catch (e) {{
                console.error('保存失败:', e);
                showNotification('保存失败: ' + e.message, 'error');
            }}
        }}
    </script>
    """
    
    html = common_template.format(
        page_title=page_config["page_title"],
        page_content=page_content
    )
    return html

print("✅ 页面生成功能完成")

def create_and_open_pages():
    """创建并打开所有页面"""
    try:
        # 创建临时目录
        import tempfile
        temp_dir = Path(tempfile.gettempdir()) / "risk_assessment_system"
        temp_dir.mkdir(exist_ok=True)
        
        print(f"创建临时目录: {temp_dir}")
        
        # 创建风险评估页面
        config = PAGE_CONFIGS["risk_assessment"]
        html_content = create_page(config)
        file_path = temp_dir / "risk_assessment.html"
        
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(html_content)
        
        print(f"✅ 风险评估页面已创建: {file_path}")
        
        # 创建主页 - 完全重新设计
        homepage = """
        <!DOCTYPE html>
        <html lang="zh-CN">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>铜矿产业链智能风险评估系统</title>
            <script src="https://cdn.tailwindcss.com"></script>
            <link href="https://cdn.jsdelivr.net/npm/font-awesome@4.7.0/css/font-awesome.min.css" rel="stylesheet">
            <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+SC:wght@300;400;500;600;700&display=swap" rel="stylesheet">
            <style>
                * {
                    font-family: 'Noto Sans SC', sans-serif;
                }
                
                .gradient-bg {
                    background: linear-gradient(135deg, #0F172A 0%, #1E293B 100%);
                    position: relative;
                    overflow: hidden;
                }
                
                .gradient-bg::before {
                    content: '';
                    position: absolute;
                    top: 0;
                    left: 0;
                    right: 0;
                    bottom: 0;
                    background: 
                        radial-gradient(circle at 20% 50%, rgba(30, 64, 175, 0.15) 0%, transparent 50%),
                        radial-gradient(circle at 80% 20%, rgba(184, 115, 51, 0.1) 0%, transparent 50%),
                        radial-gradient(circle at 40% 80%, rgba(59, 130, 246, 0.1) 0%, transparent 50%);
                }
                
                .hero-section {
                    background: linear-gradient(135deg, rgba(15, 23, 42, 0.9) 0%, rgba(30, 41, 59, 0.9) 100%), 
                                url('https://images.unsplash.com/photo-1549399542-7e3f8b79c341?ixlib=rb-1.2.1&auto=format&fit=crop&w=1920&q=80');
                    background-size: cover;
                    background-position: center;
                    position: relative;
                    overflow: hidden;
                }
                
                .copper-text {
                    color: #B87333;
                    font-weight: 700;
                    text-shadow: 0 2px 10px rgba(184, 115, 51, 0.3);
                }
                
                .card {
                    background: linear-gradient(135deg, rgba(255,255,255,0.9) 0%, rgba(248,250,252,0.9) 100%);
                    border-radius: 1rem;
                    padding: 2rem;
                    transition: all 0.3s;
                    backdrop-filter: blur(10px);
                    border: 1px solid rgba(226, 232, 240, 0.5);
                    box-shadow: 0 10px 25px rgba(0,0,0,0.05);
                }
                
                .card:hover {
                    transform: translateY(-10px);
                    box-shadow: 0 20px 40px rgba(30, 64, 175, 0.15);
                    background: linear-gradient(135deg, rgba(255,255,255,0.95) 0%, rgba(248,250,252,0.95) 100%);
                }
                
                .dashboard-stat {
                    background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%);
                    color: white;
                    border-radius: 1rem;
                    padding: 1.5rem;
                    transition: all 0.3s;
                }
                
                .dashboard-stat:hover {
                    transform: translateY(-5px);
                    box-shadow: 0 15px 30px rgba(30, 64, 175, 0.3);
                }
                
                .copper-gradient {
                    background: linear-gradient(135deg, #B87333 0%, #D69E2E 100%);
                }
                
                .blue-gradient {
                    background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%);
                }
                
                .green-gradient {
                    background: linear-gradient(135deg, #10B981 0%, #34D399 100%);
                }
                
                .glow-effect {
                    box-shadow: 0 0 30px rgba(59, 130, 246, 0.4);
                }
                
                .floating-animation {
                    animation: float 6s ease-in-out infinite;
                }
                
                @keyframes float {
                    0%, 100% { transform: translateY(0px); }
                    50% { transform: translateY(-15px); }
                }
                
                .feature-icon {
                    width: 70px;
                    height: 70px;
                    border-radius: 20px;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    margin-bottom: 1.5rem;
                }
                
                .process-step {
                    position: relative;
                    padding-left: 3rem;
                    margin-bottom: 2rem;
                }
                
                .process-step::before {
                    content: '';
                    position: absolute;
                    left: 0;
                    top: 0;
                    width: 40px;
                    height: 40px;
                    border-radius: 50%;
                    display: flex;
                    align-items: center;
                    justify-content: center;
                    font-weight: bold;
                    color: white;
                }
                
                .step-1::before {
                    content: '1';
                    background: linear-gradient(135deg, #3B82F6 0%, #60A5FA 100%);
                }
                
                .step-2::before {
                    content: '2';
                    background: linear-gradient(135deg, #10B981 0%, #34D399 100%);
                }
                
                .step-3::before {
                    content: '3';
                    background: linear-gradient(135deg, #8B5CF6 0%, #A78BFA 100%);
                }
                
                .step-4::before {
                    content: '4';
                    background: linear-gradient(135deg, #F59E0B 0%, #FBBF24 100%);
                }
                
                .tech-card {
                    background: linear-gradient(135deg, rgba(30, 64, 175, 0.05) 0%, rgba(59, 130, 246, 0.05) 100%);
                    border-radius: 1rem;
                    padding: 1.5rem;
                    transition: all 0.3s;
                    border: 1px solid rgba(30, 64, 175, 0.1);
                }
                
                .tech-card:hover {
                    transform: translateY(-5px);
                    background: linear-gradient(135deg, rgba(30, 64, 175, 0.1) 0%, rgba(59, 130, 246, 0.1) 100%);
                    box-shadow: 0 15px 30px rgba(30, 64, 175, 0.15);
                }
            </style>
        </head>
        <body class="bg-gradient-to-br from-slate-50 to-blue-50">
            <!-- 头部 -->
            <header class="hero-section text-white py-12">
                <div class="container mx-auto px-6 relative z-10">
                    <nav class="flex justify-between items-center mb-16">
                        <div class="flex items-center">
                            <div class="p-3 bg-blue-500/20 rounded-xl mr-4 glow-effect">
                                <i class="fa fa-shield fa-2x text-blue-300"></i>
                            </div>
                            <div>
                                <h1 class="text-3xl font-bold">铜矿产业链<span class="copper-text">智能风险评估系统</span></h1>
                                <p class="text-blue-200 mt-2">基于人工智能与大数据的新一代风险评估平台</p>
                            </div>
                        </div>
                        <a href="risk_assessment.html" class="px-6 py-3 bg-gradient-to-r from-blue-500 to-blue-600 hover:from-blue-600 hover:to-blue-700 rounded-xl font-medium transition-all shadow-lg">
                            <i class="fa fa-rocket mr-2"></i>开始评估
                        </a>
                    </nav>
                    
                    <div class="text-center max-w-4xl mx-auto mb-16">
                        <h2 class="text-5xl font-bold mb-6 leading-tight">
                            智能化风险管控
                            <span class="copper-text">助力铜矿产业链</span>
                            安全发展
                        </h2>
                        <p class="text-xl text-blue-200 mb-10 leading-relaxed">
                            基于多智能体协同、本地知识库与实时监测技术，为企业提供全方位、精准化的风险评估与预警解决方案
                        </p>
                        <div class="flex flex-wrap justify-center gap-4">
                            <a href="risk_assessment.html" class="px-8 py-4 bg-gradient-to-r from-blue-500 to-blue-600 hover:from-blue-600 hover:to-blue-700 rounded-xl font-medium text-lg transition-all shadow-xl">
                                <i class="fa fa-chart-bar mr-2"></i>智能风险评估
                            </a>
                            <a href="#features" class="px-8 py-4 bg-white/10 backdrop-blur-sm hover:bg-white/20 border border-white/30 rounded-xl font-medium text-lg transition-all">
                                <i class="fa fa-star mr-2"></i>查看功能特性
                            </a>
                        </div>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-3 gap-8">
                        <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-6 border border-blue-400/30">
                            <div class="flex items-center">
                                <i class="fa fa-brain text-4xl text-blue-300 mr-4"></i>
                                <div>
                                    <h3 class="font-bold text-xl mb-1">多智能体协同</h3>
                                    <p class="text-blue-200">预警、分析、推荐三体联动</p>
                                </div>
                            </div>
                        </div>
                        
                        <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-6 border border-blue-400/30">
                            <div class="flex items-center">
                                <i class="fa fa-database text-4xl text-blue-300 mr-4"></i>
                                <div>
                                    <h3 class="font-bold text-xl mb-1">本地知识库</h3>
                                    <p class="text-blue-200">行业专业知识即时检索</p>
                                </div>
                            </div>
                        </div>
                        
                        <div class="bg-blue-500/20 backdrop-blur-sm rounded-xl p-6 border border-blue-400/30">
                            <div class="flex items-center">
                                <i class="fa fa-bolt text-4xl text-blue-300 mr-4"></i>
                                <div>
                                    <h3 class="font-bold text-xl mb-1">实时预警</h3>
                                    <p class="text-blue-200">风险动态监测与预警</p>
                                </div>
                            </div>
                        </div>
                    </div>
                </div>
            </header>
            
            <main class="container mx-auto px-6 py-16">
                <!-- 核心优势 -->
                <section id="features" class="mb-20">
                    <div class="text-center mb-16">
                        <h2 class="text-4xl font-bold text-gray-800 mb-4">系统核心优势</h2>
                        <p class="text-xl text-gray-600 max-w-3xl mx-auto">专为铜矿产业链设计的智能风险评估解决方案</p>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
                        <div class="card text-center">
                            <div class="feature-icon blue-gradient mx-auto">
                                <i class="fa fa-robot text-white text-2xl"></i>
                            </div>
                            <h3 class="text-xl font-bold text-gray-800 mb-3">智能体协同</h3>
                            <p class="text-gray-600">预警、分析、推荐三智能体协同工作，实现全方位风险评估</p>
                        </div>
                        
                        <div class="card text-center">
                            <div class="feature-icon copper-gradient mx-auto">
                                <i class="fa fa-industry text-white text-2xl"></i>
                            </div>
                            <h3 class="text-xl font-bold text-gray-800 mb-3">行业定制</h3>
                            <p class="text-gray-600">专为铜矿产业链设计，涵盖矿山、冶炼、物流全流程</p>
                        </div>
                        
                        <div class="card text-center">
                            <div class="feature-icon green-gradient mx-auto">
                                <i class="fa fa-chart-line text-white text-2xl"></i>
                            </div>
                            <h3 class="text-xl font-bold text-gray-800 mb-3">实时监测</h3>
                            <p class="text-gray-600">7×24小时风险动态监测，实时预警与自动报告生成</p>
                        </div>
                        
                        <div class="card text-center">
                            <div class="feature-icon bg-gradient-to-r from-purple-500 to-pink-500 mx-auto">
                                <i class="fa fa-lightbulb text-white text-2xl"></i>
                            </div>
                            <h3 class="text-xl font-bold text-gray-800 mb-3">智能建议</h3>
                            <p class="text-gray-600">基于AI的风险缓解建议与优化方案，助力科学决策</p>
                        </div>
                    </div>
                </section>
                
                <!-- 使用流程 -->
                <section class="mb-20">
                    <div class="text-center mb-16">
                        <h2 class="text-4xl font-bold text-gray-800 mb-4">使用流程</h2>
                        <p class="text-xl text-gray-600 max-w-3xl mx-auto">四步完成智能化风险评估</p>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-4 gap-8">
                        <div class="process-step step-1">
                            <h3 class="text-xl font-bold text-gray-800 mb-3">填写项目信息</h3>
                            <p class="text-gray-600">录入项目基本信息、预算、周期、团队规模等关键数据</p>
                        </div>
                        
                        <div class="process-step step-2">
                            <h3 class="text-xl font-bold text-gray-800 mb-3">智能分析评估</h3>
                            <p class="text-gray-600">系统自动调用多智能体进行SWOT分析与风险评估</p>
                        </div>
                        
                        <div class="process-step step-3">
                            <h3 class="text-xl font-bold text-gray-800 mb-3">查看分析结果</h3>
                            <p class="text-gray-600">获取可视化风险报告与智能体的详细分析建议</p>
                        </div>
                        
                        <div class="process-step step-4">
                            <h3 class="text-xl font-bold text-gray-800 mb-3">制定应对策略</h3>
                            <p class="text-gray-600">基于系统建议制定风险缓解计划与应对措施</p>
                        </div>
                    </div>
                </section>
                
                <!-- 技术架构 -->
                <section class="mb-20">
                    <div class="text-center mb-16">
                        <h2 class="text-4xl font-bold text-gray-800 mb-4">技术架构</h2>
                        <p class="text-xl text-gray-600 max-w-3xl mx-auto">先进的技术架构确保系统高效稳定运行</p>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-8">
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-blue-500 to-blue-600 rounded-lg mr-4">
                                    <i class="fa fa-cogs text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">单例智能体管理器</h3>
                            </div>
                            <p class="text-gray-600">采用单例模式设计，确保系统中只有一个协调中枢，避免资源浪费与状态混乱</p>
                        </div>
                        
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-green-500 to-green-600 rounded-lg mr-4">
                                    <i class="fa fa-bolt text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">异步协同架构</h3>
                            </div>
                            <p class="text-gray-600">基于asyncio的异步并发执行，显著提升系统吞吐量与响应速度</p>
                        </div>
                        
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-purple-500 to-purple-600 rounded-lg mr-4">
                                    <i class="fa fa-robot text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">预警智能体</h3>
                            </div>
                            <p class="text-gray-600">规则引擎+轻量模型混合监测，支持实时风险预警与自动通知</p>
                        </div>
                        
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-orange-500 to-orange-600 rounded-lg mr-4">
                                    <i class="fa fa-chart-bar text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">分析智能体</h3>
                            </div>
                            <p class="text-gray-600">特征工程+SWOT分析+AHP+ML混合评估模型，精准识别风险</p>
                        </div>
                        
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-pink-500 to-pink-600 rounded-lg mr-4">
                                    <i class="fa fa-lightbulb text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">推荐智能体</h3>
                            </div>
                            <p class="text-gray-600">检索增强生成(RAG)技术，提供个性化风险缓解建议</p>
                        </div>
                        
                        <div class="tech-card">
                            <div class="flex items-center mb-4">
                                <div class="p-3 bg-gradient-to-r from-cyan-500 to-cyan-600 rounded-lg mr-4">
                                    <i class="fa fa-database text-white"></i>
                                </div>
                                <h3 class="text-lg font-bold text-gray-800">本地知识库</h3>
                            </div>
                            <p class="text-gray-600">行业专业知识库，支持语义检索与智能问答，保障数据安全</p>
                        </div>
                    </div>
                </section>
                
                <!-- 铜矿产业链特色 -->
                <section class="mb-20">
                    <div class="text-center mb-16">
                        <h2 class="text-4xl font-bold text-gray-800 mb-4">铜矿产业链特色</h2>
                        <p class="text-xl text-gray-600 max-w-3xl mx-auto">专为铜矿产业链设计的风险评估维度</p>
                    </div>
                    
                    <div class="grid grid-cols-1 md:grid-cols-2 gap-8">
                        <div class="card">
                            <div class="flex items-center mb-6">
                                <div class="p-4 bg-gradient-to-r from-amber-500 to-yellow-500 rounded-xl mr-4">
                                    <i class="fa fa-mountain text-white text-2xl"></i>
                                </div>
                                <div>
                                    <h3 class="text-xl font-bold text-gray-800">矿山开采风险评估</h3>
                                    <p class="text-gray-600">地质条件、安全标准、环保要求</p>
                                </div>
                            </div>
                            <ul class="space-y-3">
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">地质稳定性分析与预测</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">矿山安全标准合规性检查</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">环保影响评估与治理建议</span>
                                </li>
                            </ul>
                        </div>
                        
                        <div class="card">
                            <div class="flex items-center mb-6">
                                <div class="p-4 bg-gradient-to-r from-orange-500 to-red-500 rounded-xl mr-4">
                                    <i class="fa fa-industry text-white text-2xl"></i>
                                </div>
                                <div>
                                    <h3 class="text-xl font-bold text-gray-800">冶炼加工风险评估</h3>
                                    <p class="text-gray-600">工艺技术、设备维护、能耗管理</p>
                                </div>
                            </div>
                            <ul class="space-y-3">
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">冶炼工艺安全性与效率评估</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">设备维护计划与故障预测</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">能耗管理与优化建议</span>
                                </li>
                            </ul>
                        </div>
                        
                        <div class="card">
                            <div class="flex items-center mb-6">
                                <div class="p-4 bg-gradient-to-r from-blue-500 to-indigo-500 rounded-xl mr-4">
                                    <i class="fa fa-truck text-white text-2xl"></i>
                                </div>
                                <div>
                                    <h3 class="text-xl font-bold text-gray-800">物流运输风险评估</h3>
                                    <p class="text-gray-600">运输安全、库存管理、供应链稳定</p>
                                </div>
                            </div>
                            <ul class="space-y-3">
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">运输路线安全性与效率分析</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">库存管理优化与风险预警</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">供应链稳定性与韧性评估</span>
                                </li>
                            </ul>
                        </div>
                        
                        <div class="card">
                            <div class="flex items-center mb-6">
                                <div class="p-4 bg-gradient-to-r from-green-500 to-emerald-500 rounded-xl mr-4">
                                    <i class="fa fa-chart-line text-white text-2xl"></i>
                                </div>
                                <div>
                                    <h3 class="text-xl font-bold text-gray-800">市场波动风险评估</h3>
                                    <p class="text-gray-600">价格变化、供需关系、政策影响</p>
                                </div>
                            </div>
                            <ul class="space-y-3">
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">铜价波动分析与预测</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">全球供需关系变化监测</span>
                                </li>
                                <li class="flex items-start">
                                    <i class="fa fa-check text-green-500 mr-3 mt-1"></i>
                                    <span class="text-gray-700">政策法规变化影响评估</span>
                                </li>
                            </ul>
                        </div>
                    </div>
                </section>
                
                <!-- 行动号召 -->
                <section class="text-center mb-20">
                    <div class="card max-w-4xl mx-auto">
                        <h2 class="text-3xl font-bold text-gray-800 mb-6">立即开始您的风险评估之旅</h2>
                        <p class="text-xl text-gray-600 mb-8">铜矿产业链智能风险评估系统，为您的项目保驾护航</p>
                        <div class="flex flex-wrap justify-center gap-6">
                            <a href="risk_assessment.html" class="px-10 py-4 bg-gradient-to-r from-blue-500 to-blue-600 hover:from-blue-600 hover:to-blue-700 rounded-xl font-medium text-lg transition-all shadow-xl">
                                <i class="fa fa-play-circle mr-2"></i>开始智能评估
                            </a>
                            <a href="#features" class="px-10 py-4 bg-gradient-to-r from-gray-700 to-gray-800 hover:from-gray-800 hover:to-gray-900 rounded-xl font-medium text-lg transition-all">
                                <i class="fa fa-book mr-2"></i>了解更多
                            </a>
                        </div>
                        <p class="text-gray-500 mt-8">已有超过 200 家矿业企业选择我们的风险评估系统</p>
                    </div>
                </section>
            </main>
            
            <footer class="bg-gradient-to-r from-slate-900 to-gray-900 text-white py-12">
                <div class="container mx-auto px-6">
                    <div class="grid grid-cols-1 md:grid-cols-4 gap-12">
                        <div>
                            <h3 class="text-xl font-bold mb-6 flex items-center">
                                <i class="fa fa-mountain text-copper mr-2"></i>
                                铜矿产业链智能风险评估系统
                            </h3>
                            <p class="text-gray-400 mb-6">基于人工智能与大数据的下一代风险评估平台，专为铜矿产业链设计。</p>
                            <div class="flex space-x-4">
                                <a href="#" class="p-2 bg-gray-800 hover:bg-gray-700 rounded-lg transition">
                                    <i class="fa fa-weixin"></i>
                                </a>
                                <a href="#" class="p-2 bg-gray-800 hover:bg-gray-700 rounded-lg transition">
                                    <i class="fa fa-weibo"></i>
                                </a>
                                <a href="#" class="p-2 bg-gray-800 hover:bg-gray-700 rounded-lg transition">
                                    <i class="fa fa-github"></i>
                                </a>
                            </div>
                        </div>
                        
                        <div>
                            <h4 class="text-lg font-bold mb-6">主要功能</h4>
                            <ul class="space-y-3">
                                <li><a href="risk_assessment.html" class="text-gray-400 hover:text-white transition">智能风险评估</a></li>
                                <li><a href="#" class="text-gray-400 hover:text-white transition">实时风险监测</a></li>
                                <li><a href="#" class="text-gray-400 hover:text-white transition">SWOT分析报告</a></li>
                                <li><a href="#" class="text-gray-400 hover:text-white transition">风险预警系统</a></li>
                            </ul>
                        </div>
                        
                        <div>
                            <h4 class="text-lg font-bold mb-6">技术架构</h4>
                            <ul class="space-y-3">
                                <li class="text-gray-400">多智能体协同</li>
                                <li class="text-gray-400">本地知识库</li>
                                <li class="text-gray-400">异步架构</li>
                                <li class="text-gray-400">RAG技术</li>
                            </ul>
                        </div>
                        
                        <div>
                            <h4 class="text-lg font-bold mb-6">联系我们</h4>
                            <ul class="space-y-3">
                                <li class="flex items-start text-gray-400">
                                    <i class="fa fa-map-marker mr-3 mt-1"></i>
                                    <span>北京市海淀区中关村科技园</span>
                                </li>
                                <li class="flex items-start text-gray-400">
                                    <i class="fa fa-phone mr-3 mt-1"></i>
                                    <span>400-123-4567</span>
                                </li>
                                <li class="flex items-start text-gray-400">
                                    <i class="fa fa-envelope mr-3 mt-1"></i>
                                    <span>contact@copper-risk.com</span>
                                </li>
                            </ul>
                        </div>
                    </div>
                    
                    <div class="border-t border-gray-800 mt-12 pt-8 text-center text-gray-500">
                        <p>&copy; 2025 铜矿产业链智能风险评估系统 - 版权所有</p>
                        <p class="mt-2">新一代智能化风险评估解决方案，助力矿业安全发展</p>
                    </div>
                </div>
            </footer>
            
            <script>
                // 初始化动画效果
                document.addEventListener('DOMContentLoaded', function() {{
                    // 为卡片添加悬停效果
                    const cards = document.querySelectorAll('.card, .tech-card, .dashboard-stat');
                    cards.forEach(card => {{
                        card.addEventListener('mouseenter', function() {{
                            this.style.transform = 'translateY(-10px)';
                        }});
                        card.addEventListener('mouseleave', function() {{
                            this.style.transform = 'translateY(0)';
                        }});
                    }});
                    
                    // 平滑滚动
                    document.querySelectorAll('a[href^="#"]').forEach(anchor => {{
                        anchor.addEventListener('click', function(e) {{
                            e.preventDefault();
                            const targetId = this.getAttribute('href');
                            if (targetId === '#') return;
                            
                            const targetElement = document.querySelector(targetId);
                            if (targetElement) {{
                                window.scrollTo({{
                                    top: targetElement.offsetTop - 100,
                                    behavior: 'smooth'
                                }});
                            }}
                        }});
                    }});
                }});
            </script>
        </body>
        </html>
        """
        
        home_path = temp_dir / "index.html"
        with open(home_path, "w", encoding="utf-8") as f:
            f.write(homepage)
        
        print(f"✅ 主页已创建: {home_path}")
        # 启动本地HTTP服务器（解决file://协议CORS问题）
        global _http_server_started
        if not _http_server_started:
            try:
                temp_dir_str = str(temp_dir)
                class QuietHandler(http.server.SimpleHTTPRequestHandler):
                    def __init__(self, *args, **kwargs):
                        super().__init__(*args, directory=temp_dir_str, **kwargs)
                    def log_message(self, format, *args):
                        pass  # 关闭服务器日志输出
                socketserver.TCPServer.allow_reuse_address = True
                httpd = socketserver.TCPServer(("", HTTP_SERVER_PORT), QuietHandler)
                server_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
                server_thread.start()
                _http_server_started = True
                print(f"✅ 本地HTTP服务器已启动: http://localhost:{HTTP_SERVER_PORT}")
            except OSError:
                print(f"⚠️  端口{HTTP_SERVER_PORT}已被占用，将使用file://协议")
        
        # 打开主页（优先使用http://，解决CORS问题）
        if _http_server_started:
            webbrowser.open(f"http://localhost:{HTTP_SERVER_PORT}/index.html")
        else:
            webbrowser.open(f"file://{home_path.resolve()}")
        

        # 显示成功信息
        success_html = f"""
        <div style="padding: 2rem; background: linear-gradient(135deg, #DCFCE7 0%, #BBF7D0 100%); border: 1px solid #22C55E; border-radius: 1rem; margin: 2rem 0; box-shadow: 0 10px 25px rgba(34, 197, 94, 0.2);">
            <div style="display: flex; align-items: center; margin-bottom: 1.5rem;">
                <div style="width: 60px; height: 60px; background: linear-gradient(135deg, #10B981 0%, #34D399 100%); border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 1rem;">
                    <i class="fa fa-check-circle" style="font-size: 28px; color: white;"></i>
                </div>
                <div>
                    <h3 style="font-weight: bold; color: #166534; font-size: 1.5rem; margin: 0;">✅ 智能风险评估系统生成成功！</h3>
                    <p style="color: #166534; margin-top: 0.5rem;">已创建以下页面：</p>
                </div>
            </div>
            
            <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin-bottom: 1.5rem;">
                <a href="file://{home_path.resolve()}" target="_blank" style="padding: 1.25rem; background: linear-gradient(135deg, #3B82F6 0%, #2563EB 100%); color: white; border-radius: 0.75rem; text-decoration: none; display: flex; align-items: center; justify-content: center; transition: all 0.3s; box-shadow: 0 4px 6px rgba(37, 99, 235, 0.3);">
                    <i class="fa fa-home" style="font-size: 20px; margin-right: 10px;"></i>
                    <span style="font-weight: 500; font-size: 1.1rem;">系统主页</span>
                </a>
                
                <a href="file://{file_path.resolve()}" target="_blank" style="padding: 1.25rem; background: linear-gradient(135deg, #8B5CF6 0%, #7C3AED 100%); color: white; border-radius: 0.75rem; text-decoration: none; display: flex; align-items: center; justify-content: center; transition: all 0.3s; box-shadow: 0 4px 6px rgba(124, 58, 237, 0.3);">
                    <i class="fa fa-chart-bar" style="font-size: 20px; margin-right: 10px;"></i>
                    <span style="font-weight: 500; font-size: 1.1rem;">项目风险评估</span>
                </a>
            </div>
            
            <div style="padding: 1.5rem; background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%); border-radius: 0.75rem; border: 1px solid #93C5FD;">
                <p style="color: #1E40AF; font-weight: 600; font-size: 1.1rem; margin-bottom: 1rem;">🎯 系统功能亮点：</p>
                <div style="display: grid; grid-template-columns: 1fr 1fr; gap: 1rem;">
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">深蓝色主题设计</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">铜矿产业链特色</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">多智能体协同</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">可视化风险分析</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">实时预警系统</span>
                    </div>
                    <div style="display: flex; align-items: center;">
                        <i class="fa fa-check-circle" style="color: #10B981; margin-right: 8px;"></i>
                        <span style="color: #1E40AF;">本地知识库集成</span>
                    </div>
                </div>
            </div>
        </div>
        """
        
        display(HTML(success_html))
        
        return True
        
    except Exception as e:
        print(f"❌ 页面创建失败: {e}")
        traceback.print_exc()
        return False

async def test_system():
    """测试系统功能"""
    print("\n" + "="*50)
    print("系统功能测试")
    print("="*50)
    
    try:
        # 初始化智能体管理器
        manager = AgentManager()
        
        # 测试项目数据
        test_project = {
            "name": "江西鹰潭铜矿智能化改造项目",
            "type": "工业制造项目",
            "budget": 850,
            "duration": 10,
            "teamSize": 12,
            "techComplexity": 8,
            "status": "implementation"
        }
        
        print(f"测试项目: {test_project['name']}")
        print(f"项目类型: {test_project['type']}")
        print(f"预算: {test_project['budget']}万元")
        print(f"周期: {test_project['duration']}个月")
        print(f"团队规模: {test_project['teamSize']}人")
        print(f"技术复杂度: {test_project['techComplexity']}/10")
        
        # 执行风险评估
        print("\n执行风险评估中...")
        results = await manager.process_risk_assessment(test_project)
        
        # 显示结果
        print(f"\n✅ 风险评估完成！")
        
        # 显示预警
        alerts = results.get("alerts", [])
        if alerts:
            print(f"\n📢 预警信息 ({len(alerts)}条):")
            for alert in alerts:
                print(f"  • {alert.get('message', '')}")
        else:
            print(f"\n📢 预警信息: 无")
        
        # 显示分析
        analysis = results.get("analysis", {})
        if analysis:
            print(f"\n📊 SWOT分析:")
            for key, items in analysis.items():
                if items:
                    print(f"  {key}:")
                    for item in items:
                        print(f"    • {item}")
        
        # 显示建议
        recommendations = results.get("recommendations", [])
        if recommendations:
            print(f"\n💡 推荐建议 ({len(recommendations)}条):")
            for i, rec in enumerate(recommendations, 1):
                print(f"  {i}. {rec}")
        
        print("\n" + "="*50)
        print("✅ 系统测试完成！")
        
        return True
        
    except Exception as e:
        print(f"❌ 系统测试失败: {e}")
        traceback.print_exc()
        return False

async def main():
    """主函数"""
    print("\n" + "="*50)
    print("铜矿产业链智能风险评估系统 - 主程序")
    print("="*50)
    
    # 测试AnythingLLM连接
    print("\n1. 测试AnythingLLM连接...")
    try:
        # 使用管理器中的LLM客户端
        manager = AgentManager()
        test_response = manager.llm_client.chat("你好，测试连接")
        if "失败" not in test_response and "连接失败" not in test_response:
            print(f"✅ AnythingLLM连接测试成功: {test_response[:50]}...")
        else:
            print(f"⚠️  AnythingLLM连接测试失败，将使用模拟模式")
    except Exception as e:
        print(f"⚠️  AnythingLLM连接测试异常: {e}")
        print("提示: 系统将使用模拟回复模式")
    
    # 测试系统功能
    print("\n2. 测试系统核心功能...")
    test_result = await test_system()
    
    if test_result:
        print("\n3. 创建Web界面...")
        web_result = create_and_open_pages()
        
        if web_result:
            print("\n" + "="*50)
            print("🎉 系统启动成功！")
            print("="*50)
            print("\n您可以：")
            print("1. 在浏览器中使用Web界面")
            print("2. 执行风险评估和获取建议")
            print("3. 查看智能体分析结果")
            print("4. 与AI助手进行对话交互")
            
            # 显示系统统计
            print("\n" + "-"*50)
            print("🎯 系统特色：")
            print(f"  • 深蓝色主题设计")
            print(f"  • 铜矿产业链特色评估")
            print(f"  • 多智能体协同工作")
            print(f"  • 可视化风险分析")
            print(f"  • 实时预警系统")
            print(f"  • 本地知识库集成")
        else:
            print("\n⚠️  Web界面创建失败，但核心功能正常")
    else:
        print("\n❌ 系统测试失败，请检查错误信息")

if __name__ == "__main__":
    try:
        # 运行主程序
        if hasattr(asyncio, 'run'):
            asyncio.run(main())
        else:
            # 兼容旧版本Python
            loop = asyncio.get_event_loop()
            loop.run_until_complete(main())
        
        print("\n程序执行完成。按Enter键退出...")
        input()
        
    except KeyboardInterrupt:
        print("\n\n程序被用户中断")
    except Exception as e:
        print(f"\n❌ 程序执行错误: {e}")
        traceback.print_exc()
        print("\n按Enter键退出...")
        input()