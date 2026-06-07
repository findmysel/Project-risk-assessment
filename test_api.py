"""
测试API服务器
"""
import requests
import json

# 测试数据
test_data = {
    "name": "测试铜矿项目",
    "budget": 50000,
    "duration": 36,
    "teamSize": 150,
    "techComplexity": 7
}

print("发送评估请求...")
print(f"请求数据: {json.dumps(test_data, ensure_ascii=False, indent=2)}")

try:
    response = requests.post(
        'http://localhost:5000/api/assess',
        json=test_data,
        timeout=30
    )
    
    print(f"\n响应状态码: {response.status_code}")
    
    if response.ok:
        result = response.json()
        print("\n评估结果:")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        
        # 检查数据类型
        print("\n数据类型检查:")
        print(f"total_risk_score: {type(result.get('total_risk_score'))} = {result.get('total_risk_score')}")
        print(f"assessment_time: {type(result.get('assessment_time'))} = {result.get('assessment_time')}")
        print(f"risk_level: {type(result.get('risk_level'))} = {result.get('risk_level')}")
        
    else:
        print(f"\n错误: {response.text}")
        
except Exception as e:
    print(f"\n请求失败: {e}")
