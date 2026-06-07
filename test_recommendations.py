"""
测试建议的中文化
"""
import requests
import json

# 测试不同风险等级的项目
test_cases = [
    {
        "name": "低风险项目",
        "budget": 10000,
        "duration": 12,
        "teamSize": 50,
        "techComplexity": 3
    },
    {
        "name": "中风险项目",
        "budget": 50000,
        "duration": 36,
        "teamSize": 150,
        "techComplexity": 7
    },
    {
        "name": "高风险项目",
        "budget": 100000,
        "duration": 60,
        "teamSize": 500,
        "techComplexity": 10
    }
]

for i, test_data in enumerate(test_cases, 1):
    print(f"\n{'='*60}")
    print(f"测试案例 {i}: {test_data['name']}")
    print(f"{'='*60}")
    
    try:
        response = requests.post(
            'http://localhost:5000/api/assess',
            json=test_data,
            timeout=30
        )
        
        if response.ok:
            result = response.json()
            
            print(f"\n总体风险评分: {result['total_risk_score']:.2f}")
            print(f"风险等级: {result['risk_level']}")
            
            print(f"\n维度评分:")
            for dim, score in result['dimension_scores'].items():
                print(f"  - {dim}: {score:.2f}")
            
            print(f"\n💡 风险管理建议:")
            for j, rec in enumerate(result['recommendations'], 1):
                print(f"  {j}. {rec}")
                # 检查是否包含英文维度名称
                if any(eng in rec for eng in ['resource', 'safety', 'market', 'environment', 'technology']):
                    print(f"     ⚠️ 警告：建议中包含英文维度名称！")
        else:
            print(f"错误: {response.status_code}")
            
    except Exception as e:
        print(f"请求失败: {e}")

print(f"\n{'='*60}")
print("测试完成！")
print(f"{'='*60}")
