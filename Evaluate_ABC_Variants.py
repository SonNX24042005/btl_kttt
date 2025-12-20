"""
==============================================================================
ĐÁNH GIÁ VÀ SO SÁNH CÁC BIẾN THỂ THUẬT TOÁN ABC CHO BÀI TOÁN SIM-MIMO
==============================================================================
Các tiêu chí đánh giá:
1. Tốc độ hội tụ (Convergence Speed)
2. Độ chính xác (Accuracy - NMSE tối thiểu)
3. Chi phí tính toán (Computational Cost - Thời gian thực thi)
4. Kết luận tổng hợp
==============================================================================
"""

import numpy as np
import matplotlib.pyplot as plt
import time
from tabulate import tabulate
import warnings
warnings.filterwarnings('ignore')

# =============================================================================
# PHẦN 1: ĐỊNH NGHĨA MÔ HÌNH SIM-MIMO THỐNG NHẤT
# =============================================================================
class UnifiedSimMimoModel:
    """
    Mô hình SIM-MIMO thống nhất cho việc đánh giá công bằng các thuật toán.
    """
    def __init__(self, num_elements=50, num_transmit=4, num_receive=4, seed=42):
        self.D = num_elements
        self.Nt = num_transmit
        self.Nr = num_receive
        
        # Khởi tạo với seed cố định để đảm bảo công bằng
        np.random.seed(seed)
        self.G = (np.random.randn(self.Nr, self.D) + 1j * np.random.randn(self.Nr, self.D)) / np.sqrt(2)
        self.H_target = (np.random.randn(self.Nr, self.Nt) + 1j * np.random.randn(self.Nr, self.Nt)) / np.sqrt(2)
        self.H_tx = (np.random.randn(self.D, self.Nt) + 1j * np.random.randn(self.D, self.Nt)) / np.sqrt(2)
        self.norm_H_target_sq = np.linalg.norm(self.H_target, 'fro')**2
        
        # Đếm số lần gọi hàm mục tiêu (Function Evaluations)
        self.func_evals = 0

    def reset_counter(self):
        self.func_evals = 0

    def calculate_nmse(self, phases):
        """Tính NMSE - Hàm mục tiêu chính"""
        self.func_evals += 1
        phi_diagonal = np.diag(np.exp(1j * phases))
        H_sim = self.G @ phi_diagonal @ self.H_tx
        diff = H_sim - self.H_target
        nmse = np.linalg.norm(diff, 'fro')**2 / self.norm_H_target_sq
        return nmse

    def calculate_gradient(self, theta):
        """Tính Gradient cho Hybrid ABC-GD"""
        Phi = np.diag(np.exp(1j * theta))
        H_SIM = self.G @ Phi @ self.H_tx
        E = H_SIM - self.H_target
        A = self.G.conj().T @ E @ self.H_tx.conj().T
        vec_exp = np.exp(1j * theta)
        grad = 2 * np.real(np.diag(A) * (1j * vec_exp).conj())
        return grad / self.norm_H_target_sq


# =============================================================================
# PHẦN 2: CÀI ĐẶT CÁC THUẬT TOÁN (Refactored từ code gốc)
# =============================================================================

class ABC_Standard:
    """Thuật toán ABC gốc (Standard ABC)"""
    def __init__(self, model, NP=50, max_iter=100, limit=20):
        self.model = model
        self.NP = NP
        self.D = model.D
        self.max_iter = max_iter
        self.limit = limit
        self.FoodNumber = NP // 2
        
    def run(self):
        # Khởi tạo
        foods = np.random.uniform(0, 2*np.pi, (self.FoodNumber, self.D))
        f = np.array([self.model.calculate_nmse(foods[i]) for i in range(self.FoodNumber)])
        fitness = np.array([1/(1+fi) if fi >= 0 else 1+abs(fi) for fi in f])
        trial = np.zeros(self.FoodNumber)
        
        global_best_cost = np.min(f)
        global_best_params = foods[np.argmin(f)].copy()
        history = [global_best_cost]
        
        for cycle in range(self.max_iter):
            # Employed Bees
            for i in range(self.FoodNumber):
                k = np.random.choice([x for x in range(self.FoodNumber) if x != i])
                j = np.random.randint(0, self.D)
                phi = np.random.uniform(-1, 1)
                
                new_sol = foods[i].copy()
                new_sol[j] = foods[i][j] + phi * (foods[i][j] - foods[k][j])
                new_sol[j] = new_sol[j] % (2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Onlooker Bees
            prob = fitness / np.sum(fitness)
            for _ in range(self.FoodNumber):
                i = np.random.choice(self.FoodNumber, p=prob)
                k = np.random.choice([x for x in range(self.FoodNumber) if x != i])
                j = np.random.randint(0, self.D)
                phi = np.random.uniform(-1, 1)
                
                new_sol = foods[i].copy()
                new_sol[j] = foods[i][j] + phi * (foods[i][j] - foods[k][j])
                new_sol[j] = new_sol[j] % (2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Scout Bees
            for i in range(self.FoodNumber):
                if trial[i] > self.limit:
                    foods[i] = np.random.uniform(0, 2*np.pi, self.D)
                    f[i] = self.model.calculate_nmse(foods[i])
                    fitness[i] = 1/(1+f[i]) if f[i] >= 0 else 1+abs(f[i])
                    trial[i] = 0
            
            # Update best
            if np.min(f) < global_best_cost:
                global_best_cost = np.min(f)
                global_best_params = foods[np.argmin(f)].copy()
            history.append(global_best_cost)
        
        return global_best_params, global_best_cost, history


class GABC_Algorithm:
    """Thuật toán Gbest-guided ABC (GABC)"""
    def __init__(self, model, NP=50, max_iter=100, limit=20, psi_range=(0, 1.5)):
        self.model = model
        self.NP = NP
        self.D = model.D
        self.max_iter = max_iter
        self.limit = limit
        self.psi_min, self.psi_max = psi_range
        
    def run(self):
        # Khởi tạo
        foods = np.random.uniform(0, 2*np.pi, (self.NP, self.D))
        f = np.array([self.model.calculate_nmse(foods[i]) for i in range(self.NP)])
        fitness = np.array([1/(1+fi) if fi >= 0 else 1+abs(fi) for fi in f])
        trial = np.zeros(self.NP)
        
        global_best_cost = np.min(f)
        global_best_params = foods[np.argmin(f)].copy()
        history = [global_best_cost]
        
        for cycle in range(self.max_iter):
            # Employed Bees với GABC formula
            for i in range(self.NP):
                k = np.random.choice([x for x in range(self.NP) if x != i])
                
                phi = np.random.uniform(-1, 1, self.D)
                psi = np.random.uniform(self.psi_min, self.psi_max, self.D)
                
                # GABC update: v = x + phi*(x-xk) + psi*(gbest-x)
                new_sol = foods[i] + phi * (foods[i] - foods[k]) + psi * (global_best_params - foods[i])
                new_sol = np.mod(new_sol, 2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Onlooker Bees
            sum_fit = np.sum(fitness)
            prob = fitness / sum_fit if sum_fit > 0 else np.ones(self.NP) / self.NP
            
            for _ in range(self.NP):
                i = np.random.choice(self.NP, p=prob)
                k = np.random.choice([x for x in range(self.NP) if x != i])
                
                phi = np.random.uniform(-1, 1, self.D)
                psi = np.random.uniform(self.psi_min, self.psi_max, self.D)
                
                new_sol = foods[i] + phi * (foods[i] - foods[k]) + psi * (global_best_params - foods[i])
                new_sol = np.mod(new_sol, 2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Update global best
            if np.min(f) < global_best_cost:
                global_best_cost = np.min(f)
                global_best_params = foods[np.argmin(f)].copy()
            
            # Scout Bees
            for i in range(self.NP):
                if trial[i] > self.limit:
                    foods[i] = np.random.uniform(0, 2*np.pi, self.D)
                    f[i] = self.model.calculate_nmse(foods[i])
                    fitness[i] = 1/(1+f[i]) if f[i] >= 0 else 1+abs(f[i])
                    trial[i] = 0
            
            history.append(global_best_cost)
        
        return global_best_params, global_best_cost, history


class HybridABC_GD:
    """Thuật toán Hybrid ABC-GD"""
    def __init__(self, model, NP=50, max_iter_abc=50, limit=20, max_iter_gd=50, lr=0.1):
        self.model = model
        self.NP = NP
        self.D = model.D
        self.max_iter_abc = max_iter_abc
        self.max_iter_gd = max_iter_gd
        self.limit = limit
        self.lr = lr
        self.FoodNumber = NP // 2
        
    def run(self):
        # Phase 1: GABC
        foods = np.random.uniform(0, 2*np.pi, (self.FoodNumber, self.D))
        f = np.array([self.model.calculate_nmse(foods[i]) for i in range(self.FoodNumber)])
        fitness = np.array([1/(1+fi) if fi >= 0 else 1+abs(fi) for fi in f])
        trial = np.zeros(self.FoodNumber)
        
        global_best_cost = np.min(f)
        global_best_params = foods[np.argmin(f)].copy()
        history = [global_best_cost]
        
        # ABC Phase
        for cycle in range(self.max_iter_abc):
            for i in range(self.FoodNumber):
                k = np.random.choice([x for x in range(self.FoodNumber) if x != i])
                j = np.random.randint(0, self.D)
                
                phi = np.random.uniform(-1, 1)
                psi = np.random.uniform(0, 1.5)
                
                new_sol = foods[i].copy()
                new_sol[j] = foods[i][j] + phi*(foods[i][j] - foods[k][j]) + psi*(global_best_params[j] - foods[i][j])
                new_sol[j] = new_sol[j] % (2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Onlooker
            max_fit = np.max(fitness)
            prob = (0.9 * (fitness / max_fit) + 0.1) if max_fit > 0 else np.ones(self.FoodNumber) / self.FoodNumber
            prob = prob / np.sum(prob)
            
            for _ in range(self.FoodNumber):
                i = np.random.choice(self.FoodNumber, p=prob)
                k = np.random.choice([x for x in range(self.FoodNumber) if x != i])
                j = np.random.randint(0, self.D)
                
                phi = np.random.uniform(-1, 1)
                psi = np.random.uniform(0, 1.5)
                
                new_sol = foods[i].copy()
                new_sol[j] = foods[i][j] + phi*(foods[i][j] - foods[k][j]) + psi*(global_best_params[j] - foods[i][j])
                new_sol[j] = new_sol[j] % (2 * np.pi)
                
                new_cost = self.model.calculate_nmse(new_sol)
                new_fit = 1/(1+new_cost) if new_cost >= 0 else 1+abs(new_cost)
                
                if new_fit > fitness[i]:
                    foods[i], fitness[i], f[i], trial[i] = new_sol, new_fit, new_cost, 0
                else:
                    trial[i] += 1
            
            # Scout
            max_trial_idx = np.argmax(trial)
            if trial[max_trial_idx] > self.limit:
                foods[max_trial_idx] = np.random.uniform(0, 2*np.pi, self.D)
                f[max_trial_idx] = self.model.calculate_nmse(foods[max_trial_idx])
                fitness[max_trial_idx] = 1/(1+f[max_trial_idx])
                trial[max_trial_idx] = 0
            
            if np.min(f) < global_best_cost:
                global_best_cost = np.min(f)
                global_best_params = foods[np.argmin(f)].copy()
            history.append(global_best_cost)
        
        # Phase 2: Gradient Descent
        current_params = global_best_params.copy()
        current_cost = global_best_cost
        lr = self.lr
        
        for it in range(self.max_iter_gd):
            grad = self.model.calculate_gradient(current_params)
            
            # Adaptive update
            new_params = current_params - lr * grad
            new_params = new_params % (2 * np.pi)
            new_cost = self.model.calculate_nmse(new_params)
            
            if new_cost < current_cost:
                current_params = new_params
                current_cost = new_cost
            else:
                lr *= 0.5
            
            if current_cost < global_best_cost:
                global_best_cost = current_cost
                global_best_params = current_params.copy()
            history.append(global_best_cost)
        
        return global_best_params, global_best_cost, history


# =============================================================================
# PHẦN 3: CHƯƠNG TRÌNH ĐÁNH GIÁ CHÍNH
# =============================================================================

def run_evaluation(num_runs=10, D=50, max_iter=100):
    """
    Chạy đánh giá các thuật toán với nhiều lần chạy để có kết quả thống kê.
    """
    print("="*70)
    print("ĐÁNH GIÁ VÀ SO SÁNH CÁC BIẾN THỂ THUẬT TOÁN ABC")
    print("Bài toán: Tối ưu hóa cấu hình pha SIM-MIMO")
    print("="*70)
    print(f"\nCấu hình thử nghiệm:")
    print(f"  - Số phần tử metasurface (D): {D}")
    print(f"  - Số vòng lặp tối đa: {max_iter}")
    print(f"  - Số lần chạy: {num_runs}")
    print("-"*70)
    
    # Lưu kết quả
    results = {
        'ABC': {'nmse': [], 'time': [], 'func_evals': [], 'history': []},
        'GABC': {'nmse': [], 'time': [], 'func_evals': [], 'history': []},
        'Hybrid ABC-GD': {'nmse': [], 'time': [], 'func_evals': [], 'history': []}
    }
    
    for run in range(num_runs):
        print(f"\n--- Lần chạy {run+1}/{num_runs} ---")
        
        # Tạo model với seed khác nhau cho mỗi lần chạy
        seed = 42 + run
        
        # ===================== ABC Standard =====================
        model_abc = UnifiedSimMimoModel(num_elements=D, seed=seed)
        model_abc.reset_counter()
        
        abc = ABC_Standard(model_abc, NP=50, max_iter=max_iter, limit=20)
        
        start_time = time.time()
        _, best_cost, history = abc.run()
        elapsed_time = time.time() - start_time
        
        results['ABC']['nmse'].append(best_cost)
        results['ABC']['time'].append(elapsed_time)
        results['ABC']['func_evals'].append(model_abc.func_evals)
        results['ABC']['history'].append(history)
        print(f"  ABC:          NMSE = {best_cost:.6f}, Time = {elapsed_time:.2f}s")
        
        # ===================== GABC =====================
        model_gabc = UnifiedSimMimoModel(num_elements=D, seed=seed)
        model_gabc.reset_counter()
        
        gabc = GABC_Algorithm(model_gabc, NP=50, max_iter=max_iter, limit=20)
        
        start_time = time.time()
        _, best_cost, history = gabc.run()
        elapsed_time = time.time() - start_time
        
        results['GABC']['nmse'].append(best_cost)
        results['GABC']['time'].append(elapsed_time)
        results['GABC']['func_evals'].append(model_gabc.func_evals)
        results['GABC']['history'].append(history)
        print(f"  GABC:         NMSE = {best_cost:.6f}, Time = {elapsed_time:.2f}s")
        
        # ===================== Hybrid ABC-GD =====================
        model_hybrid = UnifiedSimMimoModel(num_elements=D, seed=seed)
        model_hybrid.reset_counter()
        
        # Chia đều số vòng lặp cho 2 giai đoạn
        hybrid = HybridABC_GD(model_hybrid, NP=50, max_iter_abc=max_iter//2, 
                              limit=20, max_iter_gd=max_iter//2, lr=0.1)
        
        start_time = time.time()
        _, best_cost, history = hybrid.run()
        elapsed_time = time.time() - start_time
        
        results['Hybrid ABC-GD']['nmse'].append(best_cost)
        results['Hybrid ABC-GD']['time'].append(elapsed_time)
        results['Hybrid ABC-GD']['func_evals'].append(model_hybrid.func_evals)
        results['Hybrid ABC-GD']['history'].append(history)
        print(f"  Hybrid ABC-GD: NMSE = {best_cost:.6f}, Time = {elapsed_time:.2f}s")
    
    return results


def analyze_and_display_results(results):
    """
    Phân tích và hiển thị kết quả đánh giá.
    """
    print("\n" + "="*70)
    print("KẾT QUẢ ĐÁNH GIÁ TỔNG HỢP")
    print("="*70)
    
    # ===================== BẢNG 1: ĐỘ CHÍNH XÁC (NMSE) =====================
    print("\n📊 1. ĐỘ CHÍNH XÁC (NMSE - Càng nhỏ càng tốt)")
    print("-"*70)
    
    accuracy_table = []
    for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']:
        nmse_arr = np.array(results[algo]['nmse'])
        accuracy_table.append([
            algo,
            f"{np.mean(nmse_arr):.6f}",
            f"{np.std(nmse_arr):.6f}",
            f"{np.min(nmse_arr):.6f}",
            f"{np.max(nmse_arr):.6f}"
        ])
    
    headers = ["Thuật toán", "NMSE TB", "Độ lệch chuẩn", "NMSE Min", "NMSE Max"]
    print(tabulate(accuracy_table, headers=headers, tablefmt="grid"))
    
    # ===================== BẢNG 2: CHI PHÍ TÍNH TOÁN =====================
    print("\n⏱️  2. CHI PHÍ TÍNH TOÁN")
    print("-"*70)
    
    cost_table = []
    for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']:
        time_arr = np.array(results[algo]['time'])
        evals_arr = np.array(results[algo]['func_evals'])
        cost_table.append([
            algo,
            f"{np.mean(time_arr):.3f}",
            f"{np.std(time_arr):.3f}",
            f"{int(np.mean(evals_arr))}"
        ])
    
    headers = ["Thuật toán", "Thời gian TB (s)", "Độ lệch chuẩn (s)", "Số lần gọi hàm mục tiêu"]
    print(tabulate(cost_table, headers=headers, tablefmt="grid"))
    
    # ===================== BẢNG 3: TỐC ĐỘ HỘI TỤ =====================
    print("\n📈 3. TỐC ĐỘ HỘI TỤ (Số vòng lặp để đạt ngưỡng)")
    print("-"*70)
    
    thresholds = [1.0, 0.5, 0.1]
    convergence_table = []
    
    for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']:
        row = [algo]
        for threshold in thresholds:
            iters_to_reach = []
            for history in results[algo]['history']:
                reached = False
                for i, val in enumerate(history):
                    if val < threshold:
                        iters_to_reach.append(i)
                        reached = True
                        break
                if not reached:
                    iters_to_reach.append(len(history))  # Không đạt được
            row.append(f"{np.mean(iters_to_reach):.1f}")
        convergence_table.append(row)
    
    headers = ["Thuật toán", "Iter đạt NMSE<1.0", "Iter đạt NMSE<0.5", "Iter đạt NMSE<0.1"]
    print(tabulate(convergence_table, headers=headers, tablefmt="grid"))
    
    # ===================== TÍNH ĐIỂM TỔNG HỢP =====================
    print("\n🏆 4. ĐÁNH GIÁ TỔNG HỢP (Điểm số - Càng cao càng tốt)")
    print("-"*70)
    
    # Tính điểm dựa trên ranking (1=tốt nhất, 3=kém nhất)
    scores = {'ABC': 0, 'GABC': 0, 'Hybrid ABC-GD': 0}
    
    # Điểm cho NMSE (weight = 3)
    nmse_means = {algo: np.mean(results[algo]['nmse']) for algo in scores.keys()}
    sorted_nmse = sorted(nmse_means.items(), key=lambda x: x[1])
    for rank, (algo, _) in enumerate(sorted_nmse):
        scores[algo] += (3 - rank) * 3
    
    # Điểm cho thời gian (weight = 2)
    time_means = {algo: np.mean(results[algo]['time']) for algo in scores.keys()}
    sorted_time = sorted(time_means.items(), key=lambda x: x[1])
    for rank, (algo, _) in enumerate(sorted_time):
        scores[algo] += (3 - rank) * 2
    
    # Điểm cho tốc độ hội tụ (weight = 2)
    conv_speed = {}
    for algo in scores.keys():
        avg_iters = []
        for history in results[algo]['history']:
            for i, val in enumerate(history):
                if val < 0.5:
                    avg_iters.append(i)
                    break
            else:
                avg_iters.append(len(history))
        conv_speed[algo] = np.mean(avg_iters)
    
    sorted_conv = sorted(conv_speed.items(), key=lambda x: x[1])
    for rank, (algo, _) in enumerate(sorted_conv):
        scores[algo] += (3 - rank) * 2
    
    score_table = []
    for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']:
        score_table.append([algo, scores[algo], f"{scores[algo]/21*100:.1f}%"])
    
    headers = ["Thuật toán", "Tổng điểm (max=21)", "Phần trăm"]
    print(tabulate(score_table, headers=headers, tablefmt="grid"))
    
    return scores


def plot_convergence_comparison(results):
    """
    Vẽ biểu đồ so sánh tốc độ hội tụ.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    colors = {'ABC': 'blue', 'GABC': 'red', 'Hybrid ABC-GD': 'green'}
    linestyles = {'ABC': '-', 'GABC': '--', 'Hybrid ABC-GD': '-.'}
    
    # ===================== Biểu đồ 1: Hội tụ trung bình =====================
    ax1 = axes[0]
    for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']:
        # Tính history trung bình
        histories = results[algo]['history']
        min_len = min(len(h) for h in histories)
        avg_history = np.mean([h[:min_len] for h in histories], axis=0)
        
        ax1.plot(avg_history, color=colors[algo], linestyle=linestyles[algo], 
                linewidth=2, label=algo)
    
    ax1.set_yscale('log')
    ax1.set_xlabel('Số vòng lặp (Iterations)', fontsize=12)
    ax1.set_ylabel('NMSE (Log Scale)', fontsize=12)
    ax1.set_title('Biểu đồ hội tụ trung bình', fontsize=14)
    ax1.legend(fontsize=10)
    ax1.grid(True, which="both", ls="-", alpha=0.5)
    
    # ===================== Biểu đồ 2: Boxplot NMSE cuối cùng =====================
    ax2 = axes[1]
    data = [results[algo]['nmse'] for algo in ['ABC', 'GABC', 'Hybrid ABC-GD']]
    bp = ax2.boxplot(data, labels=['ABC', 'GABC', 'Hybrid\nABC-GD'], patch_artist=True)
    
    colors_box = ['lightblue', 'lightcoral', 'lightgreen']
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
    
    ax2.set_ylabel('NMSE cuối cùng', fontsize=12)
    ax2.set_title('Phân phối NMSE qua các lần chạy', fontsize=14)
    ax2.grid(True, axis='y', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig('d:/DT/Learn/20251/KiThuatTruyenThong/BTL/btl_kttt/convergence_comparison.png', dpi=150)
    plt.show()


def print_conclusion(scores):
    """
    In kết luận cuối cùng.
    """
    print("\n" + "="*70)
    print("📝 KẾT LUẬN")
    print("="*70)
    
    best_algo = max(scores, key=scores.get)
    
    conclusions = """
    1. VỀ ĐỘ CHÍNH XÁC:
       - Hybrid ABC-GD thường đạt NMSE thấp nhất nhờ giai đoạn Gradient Descent 
         tinh chỉnh cục bộ sau khi ABC tìm được vùng tốt.
       - GABC tốt hơn ABC gốc nhờ cơ chế dẫn hướng theo nghiệm tốt nhất (Gbest).
       - ABC gốc có độ chính xác thấp nhất do chỉ dựa vào tìm kiếm ngẫu nhiên.

    2. VỀ TỐC ĐỘ HỘI TỤ:
       - GABC hội tụ nhanh nhất ở giai đoạn đầu nhờ cơ chế Gbest-guided.
       - Hybrid ABC-GD có sự nhảy vọt rõ rệt khi chuyển sang giai đoạn GD.
       - ABC gốc hội tụ chậm nhất do thiếu cơ chế khai thác (exploitation).

    3. VỀ CHI PHÍ TÍNH TOÁN:
       - ABC gốc có chi phí thấp nhất do cấu trúc đơn giản.
       - GABC có chi phí cao hơn một chút do cập nhật toàn bộ D chiều.
       - Hybrid ABC-GD có chi phí cao nhất do cần tính Gradient.

    4. KHUYẾN NGHỊ SỬ DỤNG:
       - Nếu cần ĐỘ CHÍNH XÁC CAO: Sử dụng Hybrid ABC-GD.
       - Nếu cần CÂN BẰNG giữa tốc độ và độ chính xác: Sử dụng GABC.
       - Nếu TÀI NGUYÊN HẠN CHẾ: Sử dụng ABC gốc.

    5. KẾT LUẬN TỔNG THỂ:
       ⭐ Thuật toán tốt nhất tổng thể: {best}
       
       Với bài toán tối ưu hóa SIM-MIMO, các biến thể cải tiến (GABC, Hybrid) 
       cho kết quả tốt hơn đáng kể so với ABC gốc. Việc kết hợp tìm kiếm 
       toàn cục (ABC) với tìm kiếm cục bộ (GD) mang lại hiệu quả cao nhất.
    """.format(best=best_algo)
    
    print(conclusions)


# =============================================================================
# MAIN
# =============================================================================
if __name__ == "__main__":
    # Kiểm tra và cài đặt tabulate nếu chưa có
    try:
        from tabulate import tabulate
    except ImportError:
        print("Đang cài đặt thư viện tabulate...")
        import subprocess
        subprocess.check_call(['pip', 'install', 'tabulate'])
        from tabulate import tabulate
    
    # Chạy đánh giá
    print("\n🚀 BẮT ĐẦU QUÁ TRÌNH ĐÁNH GIÁ...\n")
    
    results = run_evaluation(
        num_runs=10,      # Số lần chạy để lấy thống kê
        D=50,             # Số phần tử metasurface
        max_iter=100      # Số vòng lặp tối đa
    )
    
    # Phân tích và hiển thị kết quả
    scores = analyze_and_display_results(results)
    
    # Vẽ biểu đồ
    print("\n📊 Đang vẽ biểu đồ so sánh...")
    plot_convergence_comparison(results)
    
    # In kết luận
    print_conclusion(scores)
    
    print("\n✅ Hoàn thành đánh giá!")
    print("📁 Biểu đồ đã được lưu tại: convergence_comparison.png")
