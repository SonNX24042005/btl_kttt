import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# PHẦN 1: MÔ HÌNH HÓA BÀI TOÁN SIM-MIMO (MÔ PHỎNG)
# ==============================================================================
class SIM_MIMO_Model:
    """
    Lớp giả lập môi trường SIM-MIMO để tính toán hàm mục tiêu và Gradient.
    Mô hình toán học dựa trên công thức (9), (11) trong báo cáo.
    """
    def __init__(self, N_tx=4, N_rx=4, D_elements=50):
        self.N_tx = N_tx  # Số ăng-ten phát
        self.N_rx = N_rx  # Số ăng-ten thu
        self.D = D_elements # Số phần tử Metasurface (số biến cần tối ưu)
        
        # Khởi tạo ngẫu nhiên các ma trận kênh truyền giả lập
        # G: Kênh vật lý (N_rx x D)
        # T: Ma trận truyền dẫn từ TX đến Metasurface (D x N_tx)
        np.random.seed(42)
        self.G = (np.random.randn(N_rx, D_elements) + 1j * np.random.randn(N_rx, D_elements)) / np.sqrt(2)
        self.T = (np.random.randn(D_elements, N_tx) + 1j * np.random.randn(D_elements, N_tx)) / np.sqrt(2)
        
        # Tạo kênh mục tiêu (Target Channel) H_target giả định
        # Trong thực tế, đây thường là kết quả của phân rã SVD
        self.H_target = (np.random.randn(N_rx, N_tx) + 1j * np.random.randn(N_rx, N_tx)) / np.sqrt(2)
        self.norm_H_target_sq = np.linalg.norm(self.H_target, 'fro')**2

    def get_H_SIM(self, theta):
        """
        Tính toán ma trận kênh tổng hợp H_SIM dựa trên vector pha theta.
        Công thức đơn giản hóa: H_SIM = G * Phi * T
        Trong đó Phi = diag(exp(j*theta))
        """
        # Tạo ma trận đường chéo pha từ vector theta
        Phi = np.diag(np.exp(1j * theta))
        
        # Tính H_SIM = G @ Phi @ T
        H_SIM = self.G @ Phi @ self.T
        return H_SIM

    def calculate_nmse(self, theta):
        """
        Hàm mục tiêu: Tính Normalized Mean Square Error (NMSE).
        Công thức (11): NMSE = || beta * H_SIM - H_target ||^2 / || H_target ||^2
        Ở đây giả sử beta = 1 để đơn giản hóa.
        """
        H_SIM = self.get_H_SIM(theta)
        diff = H_SIM - self.H_target
        nmse = (np.linalg.norm(diff, 'fro')**2) / self.norm_H_target_sq
        return nmse

    def calculate_gradient(self, theta):
        """
        Tính Gradient của hàm NMSE theo theta.
        Dùng cho giai đoạn Gradient Descent.
        Đây là đạo hàm giải tích phức (Complex Gradient).
        
        Gradient xấp xỉ: d(NMSE)/d(theta)
        """
        # Tính toán forward
        Phi = np.diag(np.exp(1j * theta))
        H_SIM = self.G @ Phi @ self.T
        E = H_SIM - self.H_target # Ma trận sai số
        
        # Tính Gradient (dựa trên chuỗi đạo hàm ma trận phức)
        # grad_theta = 2 * Real { diag( (G^H @ E @ T^H) * (-1j * exp(-1j*theta)) ) } ... 
        # (Công thức dưới đây là dạng rút gọn cho mô hình G*Phi*T)
        
        # Biến đổi trung gian
        A = self.G.conj().T @ E @ self.T.conj().T
        
        # Đạo hàm riêng phần theo theta (chain rule với e^j*theta)
        # d(e^j*theta)/d(theta) = j * e^j*theta
        vec_exp = np.exp(1j * theta)
        grad = 2 * np.real(np.diag(A) * (1j * vec_exp).conj())
        
        # Chuẩn hóa gradient để tránh bước nhảy quá lớn
        return grad / self.norm_H_target_sq

# ==============================================================================
# PHẦN 2: THUẬT TOÁN HYBRID ABC-GD
# ==============================================================================
class Hybrid_ABC_GD:
    def __init__(self, model, n_bees=50, max_iter_abc=100, limit=20, 
                 max_iter_gd=50, learning_rate_gd=0.01):
        self.model = model
        self.D = model.D            # Số chiều (số biến)
        self.NP = n_bees            # Kích thước quần thể
        self.food_number = n_bees // 2 
        self.max_iter_abc = max_iter_abc
        self.limit = limit
        self.max_iter_gd = max_iter_gd
        self.lr_gd = learning_rate_gd # mu (tốc độ học)
        
        # Các biến lưu trữ
        self.foods = np.zeros((self.food_number, self.D)) # Vị trí các nguồn thức ăn (phase 0-2pi)
        self.f = np.zeros(self.food_number)               # Giá trị hàm mục tiêu (NMSE)
        self.fitness = np.zeros(self.food_number)         # Độ thích nghi
        self.trial = np.zeros(self.food_number)           # Bộ đếm số lần không cải thiện
        self.prob = np.zeros(self.food_number)            # Xác suất chọn (cho Onlooker)
        
        self.global_best_params = np.zeros(self.D)
        self.global_best_cost = float('inf')
        self.cost_history = []

    def calculate_fitness(self, cost):
        """Công thức chuyển đổi (5) trang 10"""
        if cost >= 0:
            return 1 / (1 + cost)
        else:
            return 1 + abs(cost)

    def initialization(self):
        """Khởi tạo quần thể ngẫu nhiên trong khoảng [0, 2*pi]"""
        for i in range(self.food_number):
            self.foods[i] = np.random.rand(self.D) * 2 * np.pi
            self.f[i] = self.model.calculate_nmse(self.foods[i])
            self.fitness[i] = self.calculate_fitness(self.f[i])
            self.trial[i] = 0
            
        # Tìm best ban đầu
        best_idx = np.argmin(self.f)
        self.global_best_params = self.foods[best_idx].copy()
        self.global_best_cost = self.f[best_idx]

    def update_solution(self, i, use_gbest=True):
        """
        Tạo nghiệm mới v_i.
        Sử dụng công thức GABC (6) trang 12: 
        v_ij = x_ij + phi*(x_ij - x_kj) + psi*(x_best_j - x_ij)
        """
        k = np.random.randint(0, self.food_number)
        while k == i:
            k = np.random.randint(0, self.food_number)
            
        j = np.random.randint(0, self.D)
        
        phi = np.random.uniform(-1, 1)
        psi = np.random.uniform(0, 1.5) if use_gbest else 0 # GBC factor
        
        # Công thức cập nhật vị trí
        v_j = self.foods[i, j] + phi * (self.foods[i, j] - self.foods[k, j])
        
        if use_gbest:
            v_j += psi * (self.global_best_params[j] - self.foods[i, j])
            
        # Xử lý ràng buộc biên tuần hoàn (Modulo Arithmetic - Trang 18)
        # Thay vì gán min/max, ta dùng modulo 2*pi để giữ tính chất pha
        v_j = v_j % (2 * np.pi)
        
        # Tạo vector giải pháp mới
        v_params = self.foods[i].copy()
        v_params[j] = v_j
        
        # Đánh giá Greedy Selection
        obj_val_v = self.model.calculate_nmse(v_params)
        fitness_v = self.calculate_fitness(obj_val_v)
        
        if fitness_v > self.fitness[i]:
            self.foods[i] = v_params
            self.fitness[i] = fitness_v
            self.f[i] = obj_val_v
            self.trial[i] = 0
        else:
            self.trial[i] += 1

    def employed_bees_phase(self):
        """Giai đoạn Ong thợ (có Gbest-guided)"""
        for i in range(self.food_number):
            self.update_solution(i, use_gbest=True)

    def onlooker_bees_phase(self):
        """Giai đoạn Ong quan sát"""
        # Tính xác suất (3)
        max_fit = np.max(self.fitness)
        # Tránh chia cho 0 nếu max_fit quá nhỏ
        if max_fit == 0:
            self.prob = np.ones(self.food_number) / self.food_number
        else:
            self.prob = (0.9 * (self.fitness / max_fit)) + 0.1
        
        i = 0
        t = 0
        while t < self.food_number:
            r = np.random.rand()
            if r < self.prob[i]:
                t += 1
                self.update_solution(i, use_gbest=True)
            i += 1
            if i == self.food_number:
                i = 0

    def scout_bees_phase(self):
        """Giai đoạn Ong trinh sát"""
        # Tìm nguồn thức ăn đã cạn kiệt (vượt quá limit)
        max_trial_idx = np.argmax(self.trial)
        if self.trial[max_trial_idx] > self.limit:
            # Tái tạo ngẫu nhiên (4)
            self.foods[max_trial_idx] = np.random.rand(self.D) * 2 * np.pi
            self.f[max_trial_idx] = self.model.calculate_nmse(self.foods[max_trial_idx])
            self.fitness[max_trial_idx] = self.calculate_fitness(self.f[max_trial_idx])
            self.trial[max_trial_idx] = 0

    def gradient_descent_phase(self):
        """
        Giai đoạn 2: Tinh chỉnh bằng Gradient Descent (Page 25 - Algorithm 5)
        Chiến lược 'Chạy tiếp sức' (Relay Strategy)
        CẬP NHẬT: Thêm cơ chế Adaptive Learning Rate để tránh kết quả tệ đi.
        """
        print(f"\n--- Bắt đầu giai đoạn Gradient Descent (GD) ---")
        print(f"Cost khởi điểm (từ ABC Best): {self.global_best_cost:.6f}")
        
        current_params = self.global_best_params.copy()
        current_cost = self.global_best_cost # Theo dõi cost hiện tại
        
        for it in range(self.max_iter_gd):
            # 1. Tính Gradient
            grad = self.model.calculate_gradient(current_params)
            
            # 2. Cơ chế cập nhật thích nghi (Adaptive Update)
            # Nếu bước nhảy làm cost tăng -> Giảm learning rate và thử lại
            accepted = False
            attempts = 0
            
            while not accepted and attempts < 10:
                # Cập nhật thử: x = x - mu * grad
                new_params = current_params - self.lr_gd * grad
                
                # Ràng buộc & Modulo
                new_params = new_params % (2 * np.pi)
                
                # Tính lại cost
                new_cost = self.model.calculate_nmse(new_params)
                
                if new_cost < current_cost:
                    # Chấp nhận bước nhảy nếu cost giảm
                    current_params = new_params
                    current_cost = new_cost
                    accepted = True
                else:
                    # Từ chối và giảm tốc độ học nếu cost tăng (divergence)
                    self.lr_gd *= 0.5 
                    attempts += 1
                    # Không cập nhật current_params, lặp lại vòng while với lr mới
            
            if not accepted:
                 # Nếu đã giảm LR hết mức mà vẫn không tốt hơn, giữ nguyên và dừng sớm hoặc tiếp tục với hy vọng khác
                 pass

            self.cost_history.append(current_cost)
            
            # Cập nhật global best nếu tốt hơn
            if current_cost < self.global_best_cost:
                self.global_best_cost = current_cost
                self.global_best_params = current_params.copy()
            
            if (it+1) % 10 == 0:
                print(f"GD Iter {it+1}/{self.max_iter_gd}: Best Cost = {self.global_best_cost:.8f} (LR={self.lr_gd:.6f})")

    def run(self):
        """Hàm chính để thực thi thuật toán"""
        start_time = time.time()
        self.initialization()
        
        # --- GIAI ĐOẠN 1: Gbest-guided ABC ---
        print(f"--- Bắt đầu giai đoạn ABC (GABC) ---")
        for cycle in range(self.max_iter_abc):
            self.employed_bees_phase()
            self.onlooker_bees_phase()
            self.scout_bees_phase()
            
            # Cập nhật Global Best sau mỗi vòng lặp
            best_idx = np.argmin(self.f)
            if self.f[best_idx] < self.global_best_cost:
                self.global_best_cost = self.f[best_idx]
                self.global_best_params = self.foods[best_idx].copy()
                
            self.cost_history.append(self.global_best_cost)
            
            if (cycle+1) % 10 == 0:
                print(f"ABC Cycle {cycle+1}/{self.max_iter_abc}: Best Cost (NMSE) = {self.global_best_cost:.6f}")
        
        # --- GIAI ĐOẠN 2: Gradient Descent ---
        # Chuyển nghiệm tốt nhất từ ABC sang làm đầu vào cho GD
        self.gradient_descent_phase()
        
        end_time = time.time()
        print(f"\nHoàn thành tối ưu hóa!")
        print(f"Thời gian thực thi: {end_time - start_time:.2f} giây")
        print(f"NMSE tốt nhất cuối cùng: {self.global_best_cost:.10f}")
        
        return self.cost_history

# ==============================================================================
# PHẦN 3: CHẠY THỬ NGHIỆM VÀ VẼ BIỂU ĐỒ
# ==============================================================================
if __name__ == "__main__":
    # 1. Cấu hình bài toán
    D_var = 50        # Số phần tử phase (giảm nhỏ để demo nhanh, thực tế là 2000)
    N_tx = 8          # Số anten phát
    N_rx = 4          # Số anten thu
    
    # 2. Khởi tạo mô hình
    print(f"Khởi tạo mô hình SIM-MIMO với {D_var} phần tử metasurface...")
    sim_model = SIM_MIMO_Model(N_tx=N_tx, N_rx=N_rx, D_elements=D_var)
    
    # 3. Cấu hình thuật toán Hybrid ABC-GD
    # Lưu ý: Các tham số dựa trên đề xuất phần 5.3.3 (Trang 18)
    # SN=50, Limit cao một chút, chia 2 giai đoạn rõ rệt
    optimizer = Hybrid_ABC_GD(
        model=sim_model,
        n_bees=50,              # Kích thước quần thể (SN)
        max_iter_abc=50,        # Số vòng lặp ABC (Tìm kiếm thô)
        limit=20,               # Giới hạn thử nghiệm
        max_iter_gd=50,         # Số vòng lặp GD (Tinh chỉnh)
        learning_rate_gd=0.1    # GIẢM TỐC ĐỘ HỌC: 0.5 -> 0.1 để tránh phân kỳ
    )
    
    # 4. Thực thi
    history = optimizer.run()
    
    # 5. Vẽ biểu đồ hội tụ (tương tự Hình 4 trang 14)
    plt.figure(figsize=(10, 6))
    plt.plot(history, linewidth=2, label='Hybrid ABC-GD')
    
    # Đánh dấu điểm chuyển giao (Switch Point)
    switch_point = optimizer.max_iter_abc
    plt.axvline(x=switch_point, color='r', linestyle='--', label='Switch Point (ABC -> GD)')
    
    plt.yscale('log') # Scale log trục y để thấy rõ độ hội tụ về 10^-x
    plt.xlabel('Số vòng lặp (Iterations)')
    plt.ylabel('Giá trị hàm mục tiêu (NMSE) - Log Scale')
    plt.title('Biểu đồ hội tụ của thuật toán Hybrid ABC-GD cho SIM-MIMO')
    plt.grid(True, which="both", ls="-", alpha=0.5)
    plt.legend()
    plt.show()