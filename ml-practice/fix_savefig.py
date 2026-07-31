"""Update all notebooks to save figures into images/ folder."""
import json
import os

nb_dir = r'F:\winoptimizeDir\Desktop\简相彪_task2\ml-practice'

notebooks = [
    '01_线性回归.ipynb', '02_逻辑回归.ipynb', '03_决策树.ipynb',
    '04_朴素贝叶斯.ipynb', '05_SVM.ipynb', '06_随机森林.ipynb',
    '07_梯度提升.ipynb', '08_KMeans聚类.ipynb', '09_层次聚类.ipynb',
    '10_PCA.ipynb', '11_MLP.ipynb', '12_CNN.ipynb'
]

# First, add an "os.makedirs" cell after the imports cell in each notebook
setup_cell = {
    "cell_type": "code",
    "metadata": {},
    "source": [
        "import os\n",
        "os.makedirs('images', exist_ok=True)\n",
        "print('images 文件夹已就绪')"
    ],
    "execution_count": None,
    "outputs": [],
    "id": "cell-setup-images"
}

for nb_name in notebooks:
    nb_path = os.path.join(nb_dir, nb_name)
    with open(nb_path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    
    # Insert setup cell after the first code cell (imports)
    inserted = False
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code' and not inserted:
            nb['cells'].insert(i + 1, setup_cell.copy())
            inserted = True
            break
    
    # Update all savefig paths: 'xxx.png' -> 'images/xxx.png'
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            src = cell['source']
            if isinstance(src, list):
                new_src = []
                for line in src:
                    line = line.replace("plt.savefig('", "plt.savefig('images/")
                    line = line.replace('plt.savefig("', 'plt.savefig("images/')
                    new_src.append(line)
                cell['source'] = new_src
            elif isinstance(src, str):
                src = src.replace("plt.savefig('", "plt.savefig('images/")
                src = src.replace('plt.savefig("', 'plt.savefig("images/')
                cell['source'] = src
    
    with open(nb_path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, ensure_ascii=False, indent=1)
    print(f"Updated: {nb_name}")

print("\nDone! All notebooks now save figures to images/ folder.")
