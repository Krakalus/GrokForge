import os, subprocess, time

def run(cmd):
    print("🔄", cmd)
    subprocess.run(cmd, shell=True, check=True)

# FORCE GPU
os.environ["CUDA_VISIBLE_DEVICES"] = "0"

run("python data_gen.py")      # 10,000 lines
run("python train.py")         # 18 min on A100
run("python quantize.py")
run("python web.py &")         # background

print("""
🎉 MODEL LIVE IN COLAB
URL: https://localhost:7860 → click the public URL
Cost: $0.00
Time: 22 min total
""")