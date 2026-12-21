"""Лабораторная №4. Запуск из каталога с Titanic.csv."""
from collections import Counter
from itertools import combinations
from random import Random
from time import perf_counter


def apriori_gen(previous):
    """Соединяем наборы с одинаковым префиксом и проверяем подмножества."""
    groups = {}
    for key in sorted(previous):
        groups.setdefault(key[:-1], []).append(key[-1])
    for prefix, ends in groups.items():
        for pair in combinations(ends, 2):
            candidate = prefix + pair
            if all(x in previous for x in combinations(candidate, len(candidate)-1)):
                yield candidate


def apriori(transactions, min_support):
    """Поиск по уровням с подсчётом кандидатов внутри каждой корзины."""
    rows = [sorted(set(t)) for t in transactions]
    n = len(rows)
    counts = Counter((x,) for row in rows for x in row)
    result = {}
    k = 1
    while counts:
        level = {x: c/n for x, c in counts.items() if c/n >= min_support}
        result.update(level)
        candidates = set(apriori_gen(level))
        if not candidates:
            break
        k += 1
        counts = Counter(x for row in rows for x in combinations(row, k)
                         if x in candidates)
    return result


def generate_rules(frequent_itemsets, min_confidence, min_lift=1.0,
                   max_antecedent_len=None, max_consequent_len=None):
    """Возвращает X, Y, support, confidence, lift, conviction, leverage."""
    rules = []
    for group, s in sorted(frequent_itemsets.items()):
        for k in range(1, len(group)):
            if max_antecedent_len is not None and k > max_antecedent_len:
                continue
            if max_consequent_len is not None and len(group)-k > max_consequent_len:
                continue
            for x in combinations(group, k):
                y = tuple(i for i in group if i not in x)
                a, b = frequent_itemsets[x], frequent_itemsets[y]
                confidence = s/a
                lift = confidence/b
                if confidence >= min_confidence and lift >= min_lift:
                    conv = (1-b)/(1-confidence) if confidence < 1 else float('inf')
                    rules.append((x, y, s, confidence, lift, conv, s-a*b))
    return rules


class FPNode:
    """Узел префиксного дерева со ссылкой на следующий узел того же типа."""
    def __init__(self, item=None, parent=None):
        self.item, self.parent = item, parent
        self.count = 0
        self.children = {}
        self.node_link = None


def fpgrowth(transactions, min_support):
    """Строит условные деревья, сохраняя исходный знаменатель поддержки."""
    n = len(transactions)
    result = {}

    def grow(paths, suffix):
        """Каждый путь имеет вес, равный числу его повторений."""
        freq = Counter()
        for row, weight in paths:
            for x in row:
                freq[x] += weight
        root, heads = FPNode(), {}
        for row, weight in paths:
            node = root
            for x in sorted((i for i in row if freq[i]/n >= min_support),
                            key=lambda i: (-freq[i], i)):
                if x not in node.children:
                    child = node.children[x] = FPNode(x, node)
                    child.node_link = heads.get(x)
                    heads[x] = child
                node = node.children[x]
                node.count += weight
        for x, node in heads.items():
            key = suffix + (x,)
            result[tuple(sorted(key))] = freq[x]/n
            base = []
            # Собираем префиксы всех вхождений x по горизонтальной цепочке.
            while node:
                p, path = node.parent, []
                while p.parent is not None:
                    path.append(p.item)
                    p = p.parent
                if path:
                    base.append((path, node.count))
                node = node.node_link
            if base:
                grow(base, key)

    grow([(set(t), 1) for t in transactions], ())
    return result


def load():
    """Разворачиваем агрегированные строки в отдельные корзины по Freq."""
    rows = []
    with open('Titanic.csv', encoding='utf8') as file:
        next(file)
        for line in file:
            fields = line.strip().split(',')
            if len(fields) == 6 and all(v.strip() not in ('', 'NA') for v in fields[1:]):
                rows.extend(set(fields[1:5]) for _ in range(int(fields[5])))
    print(len(rows), len(set.union(*rows)), sum(map(len, rows))/len(rows))
    print(Counter(x for row in rows for x in row))
    return rows


def benchmark():
    """Один замер на одинаковых входах без времени генерации и проверки."""
    rng = Random(42)
    times = []
    for size in (5, 10, 20):
        for n in (1000, 5000, 10000, 20000, 50000):
            rows = [rng.sample(range(300), size) for _ in range(n)]
            start = perf_counter()
            a = apriori(rows, .01)
            middle = perf_counter()
            b = fpgrowth(rows, .01)
            end = perf_counter()
            assert a == b
            times.append((size, n, round(middle-start, 5), round(end-middle, 5)))
            print(times[-1], flush=True)
    save('times.csv', 'length,N,Apriori,FP-Growth', times)
    return times


def save(name, header, rows):
    """Запись простых полей без запятых."""
    with open(name, 'w', encoding='utf8') as file:
        print(header, file=file)
        for row in rows:
            print(*row, sep=',', file=file)



def experiments(rows):
    """Проверка обоих методов и три независимых рейтинга на каждую пару порогов."""
    summary, top = [], []
    for s in (.001, .005, .01, .02, .05):
        a, b = apriori(rows, s), fpgrowth(rows, s)
        assert a == b
        for c in (.5, .7, .9):
            rules = generate_rules(a, c)
            assert rules == generate_rules(b, c)
            summary.append((s, c, len(a), len(rules)))
            for index, name in [(4, 'lift'), (3, 'confidence'), (6, 'leverage')]:
                ranked = sorted(rules, key=lambda r: (-r[index], -r[2]))
                for rank, (x, y, *metrics) in enumerate(ranked[:10], 1):
                    top.append((s, c, name, rank, '+'.join(x), '+'.join(y),
                                *(round(v, 7) for v in metrics)))
    save('summary.csv', 'support_min,confidence_min,sets,rules', summary)
    save('top.csv', 's_min,c_min,metric,rank,X,Y,support,confidence,lift,conviction,leverage', top)
    pairs = generate_rules(apriori(rows, .01), .05, 0, 1, 1)
    selected = sorted([r for r in pairs if r[4] > 1], key=lambda r: -r[4])[:24]
    print('Selected:', len(selected))
    return summary, selected


def plots(summary, times, rules):
    """Три представления одних и тех же направленных правил и графики опытов."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'lab4',
                         'axes.spines.top': False, 'axes.spines.right': False})

    def finish(name):
        """Сохраняем масштабируемую иллюстрацию."""
        plt.tight_layout()
        plt.savefig(name+'.svg', metadata={'Date': None})
        plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for c in (.5, .7, .9):
        x, _, sets, counts = zip(*(r for r in summary if r[1] == c))
        axes[0].plot(x, counts, 'o-', label=f'conf ≥ {c}')
    axes[0].plot(x, sets, 's--', label='Наборы')
    axes[0].set(xlabel='Минимальная поддержка', ylabel='Количество', title='Правила и наборы')
    for size, color in zip((5, 10, 20), ('teal', 'darkorange', 'purple')):
        _, n, a, b = zip(*(r for r in times if r[0] == size))
        axes[1].plot(n, a, 'o-', color=color, label=f'Apriori {size}')
        axes[1].plot(n, b, 'x--', color=color, label=f'FP {size}')
    axes[1].set(xlabel='Число транзакций', ylabel='Секунды', title='Время поиска')
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    finish('experiments')

    labels = sorted({side[0] for r in rules for side in r[:2]})
    angles = np.arange(len(labels))*2*np.pi/len(labels)
    pos = dict(zip(labels, zip(np.cos(angles), np.sin(angles))))
    matrix = np.full((len(labels), len(labels)), np.nan)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set(xlim=(-1.23, 1.23), ylim=(-1.23, 1.23), title='Направление X → Y • толщина пропорциональна lift')
    ax.axis('off')
    for (x,), (y,), s, c, lift, *_ in rules:
        matrix[labels.index(x), labels.index(y)] = lift
        ax.annotate('', pos[y], pos[x], arrowprops=dict(
            arrowstyle='-|>', connectionstyle='arc3,rad=.13', color='#197584',
            lw=lift*1.4, shrinkA=23, shrinkB=23, alpha=.76))
    for label, point in pos.items():
        ax.text(*point, label, ha='center', va='center',
                bbox=dict(boxstyle='round,pad=.5', fc='#e1f4ef', ec='teal'))
    finish('graph')

    fig, ax = plt.subplots(figsize=(7, 6))
    # pcolormesh сохраняет векторные ячейки в SVG.
    ax.pcolormesh(matrix, cmap='YlGnBu', vmin=1, vmax=3)
    ticks = np.arange(len(labels))+.5
    ax.set_xticks(ticks, labels, rotation=40)
    ax.set_yticks(ticks, labels)
    ax.invert_yaxis()
    ax.set(title='Lift • белые клетки вне отбора', xlabel='Следствие Y', ylabel='Условие X')
    for i, j in zip(*np.where(np.isfinite(matrix))):
        ax.text(j+.5, i+.5, f'{matrix[i,j]:.2f}', ha='center', va='center',
                color='white' if matrix[i,j] > 2.1 else 'black', fontsize=9)
    finish('heatmap')

    fig, ax = plt.subplots(figsize=(8, 5))
    points = ax.scatter([r[2] for r in rules], [r[3] for r in rules],
                        c=[r[4] for r in rules], s=85, cmap='viridis', edgecolor='black')
    fig.colorbar(points, label='Lift')
    ax.set(xlabel='Support', ylabel='Confidence', title='Частота и уверенность парных правил')
    finish('scatter')


if __name__ == '__main__':
    summary, rules = experiments(load())
    plots(summary, benchmark(), rules)

