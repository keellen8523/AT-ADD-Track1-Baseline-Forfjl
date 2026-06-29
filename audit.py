/media/chenxiaoxia/69453129-3545-418a-9067-8858849f6baf/room/room/keellen/my_miniconda/bin/python -c "
libs = ['torch', 'torchvision', 'torchaudio', 'sklearn', 'tqdm', 'numpy', 'scipy', 'pandas', 'triton']
print('\n' + '='*50 + '\n📦 当前 3.12 环境各模块真实安装状态诊断：\n' + '='*50)
for lib in libs:
    try:
        __import__(lib)
        print(f' ✅ {lib:<12} : 已成功安装，随时可用')
    except ImportError:
        print(f' ❌ {lib:<12} : 未安装 (Missing)')
print('='*50 + '\n')
"