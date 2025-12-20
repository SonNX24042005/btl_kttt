import numpy as np
import matplotlib.pyplot as plt
import time

# =============================================================================
# PHẦN 1: MÔ HÌNH HÓA BÀI TOÁN SIM-MIMO (Dựa trên Mục 5 và 6 của Báo cáo)
# =============================================================================

class SIM_MIMO_Problem:
    def __init__(self, num_elements=100):
        """
        Khởi tạo môi trường mô phỏng SIM-MIMO.
        Vì không có dữ liệu kênh thực tế, ta tạo dữ liệu ngẫu nhiên giả lập 
        cấu trúc toán học được mô tả trong báo cáo.
        
        Args:
            num_elements (D): Số lượng phần tử metasurface (Biến quyết định).
        """
        self.D = num_elements
        
        # Giả lập ma trận kênh truyền vật lý G (kích thước ngẫu nhiên tượng trưng)
        # Trong thực tế, đây là dữ liệu load từ file .mat
        self.M_rx = 4  # Số anten thu
        self.M_tx = 4  # Số anten phát
        
        # Ma trận G (Channel) phức ngẫu nhiên
        self.G = np.random.randn(self.M_rx, self.D) + 1j * np.random.randn(self.M_rx, self.D)
        
        # Ma trận Q (Combining) giả định là đơn vị để đơn giản hóa
        self.Q = np.eye(self.M_rx)
        
        # Tạo một H_target giả định (Kênh mong muốn)
        # Giả sử H_target là kết quả của một cấu hình pha lý tưởng nào đó
        ideal_phases = np.random.uniform(0, 2*np.pi, self.D)
        self.H_target = self.calculate_channel(ideal_phases)
        
        # Tính Norm của H_target để dùng cho công thức NMSE (Eq. 11 trong báo cáo)
        self.norm_H_target_sq = np.linalg.norm(self.H_target, 'fro')**2

    def calculate_channel(self, phases):
        """
        Tính toán H_SIM dựa trên vector pha đầu vào (Mục 5.1.2)
        H_SIM = Q * G * Phi
        Trong đó Phi là ma trận đường chéo chứa các phần tử e^(j*theta)
        """
        # Tạo ma trận đường chéo pha: diag(e^j*theta)
        # Ràng buộc Unit Modulus được thỏa mãn tự nhiên nhờ công thức e^j*theta
        Phi = np.diag(np.exp(1j * phases))
        
        # Tính H_SIM
        # Lưu ý: Công thức đơn giản hóa để mô phỏng: H = G * Phi
        # (Trong báo cáo có thể phức tạp hơn với nhiều lớp W_T)
        H_sim = self.G @ Phi
        # Để đơn giản chiều dữ liệu ra cho khớp H_target, ta nhân tổng hợp
        H_sim = H_sim @ np.ones((self.D, self.M_tx)) 
        return H_sim

    def objective_function(self, phases):
        """
        Hàm mục tiêu tính NMSE (Normalized Mean Square Error)
        Công thức (11): min F = || beta * H_SIM - H_target ||^2 / || H_target ||^2
        Ở đây ta giả sử beta = 1 để đơn giản hóa.
        """
        H_sim = self.calculate_channel(phases)
        
        diff = H_sim - self.H_target
        nmse = (np.linalg.norm(diff, 'fro')**2) / self.norm_H_target_sq
        return nmse

# =============================================================================
# PHẦN 2: THUẬT TOÁN GBEST-GUIDED ABC (GABC) (Dựa trên Mục 4.3 và 8.1)
# =============================================================================

class GABC_Optimizer:
    def __init__(self, problem, NP=50, max_iter=100, limit=20, psi_range=(0, 1.5)):
        """
        Args:
            problem: Đối tượng bài toán chứa hàm objective_function
            NP: Kích thước quần thể (Số lượng ong)
            max_iter (MCN): Số vòng lặp tối đa
            limit: Giới hạn số lần thử không cải thiện (cho Ong trinh sát)
            psi_range: Hệ số C cho GABC [0, 1.5] (Mục 4.3.2)
        """
        self.problem = problem
        self.NP = NP
        self.D = problem.D
        self.max_iter = max_iter
        self.limit = limit
        self.psi_min, self.psi_max = psi_range
        
        # Khởi tạo quần thể
        # Biến quyết định là Pha, nằm trong khoảng [0, 2*pi]
        self.lb = 0
        self.ub = 2 * np.pi
        
        # Quần thể: [NP, D]
        self.foods = np.random.uniform(self.lb, self.ub, (self.NP, self.D))
        self.fitness = np.zeros(self.NP)
        self.cost = np.zeros(self.NP) # Giá trị NMSE
        self.trial = np.zeros(self.NP) # Đếm số lần không cải thiện
        
        # Global Best
        self.global_best_params = np.zeros(self.D)
        self.global_best_cost = float('inf')
        
        # History để vẽ biểu đồ
        self.cost_history = []

    def calculate_fitness(self, cost):
        """
        Chuyển đổi giá trị hàm mục tiêu (NMSE) sang độ thích nghi (Fitness)
        Công thức (5) trong báo cáo: fit = 1 / (1 + cost) nếu cost >= 0
        """
        if cost >= 0:
            return 1.0 / (1.0 + cost)
        else:
            return 1.0 + abs(cost)

    def evaluate_population(self):
        for i in range(self.NP):
            nmse = self.problem.objective_function(self.foods[i])
            self.cost[i] = nmse
            self.fitness[i] = self.calculate_fitness(nmse)
            
            if self.cost[i] < self.global_best_cost:
                self.global_best_cost = self.cost[i]
                self.global_best_params = self.foods[i].copy()

    def run(self):
        print(f"Bắt đầu tối ưu GABC với D={self.D}, NP={self.NP}, MaxIter={self.max_iter}...")
        
        # Đánh giá ban đầu
        self.evaluate_population()
        self.cost_history.append(self.global_best_cost)
        
        for it in range(self.max_iter):
            # --- GIAI ĐOẠN 1: ONG THỢ (EMPLOYED BEES) ---
            for i in range(self.NP):
                # Chọn ngẫu nhiên một con ong khác k != i
                k = np.random.randint(0, self.NP)
                while k == i:
                    k = np.random.randint(0, self.NP)
                
                # Tạo nghiệm mới sử dụng công thức GABC (Eq. 6 và 18 trong báo cáo)
                # v_ij = x_ij + phi*(x_ij - x_kj) + psi*(x_best - x_ij)
                
                phi = np.random.uniform(-1, 1, self.D)
                psi = np.random.uniform(self.psi_min, self.psi_max, self.D) # Hệ số dẫn hướng Gbest
                
                # Công thức GABC cốt lõi:
                new_solution = self.foods[i] + \
                               phi * (self.foods[i] - self.foods[k]) + \
                               psi * (self.global_best_params - self.foods[i])
                
                # Xử lý ràng buộc biên: Modulo 2*pi (Mục 5.3.3 - Boundary Handling)
                # Đảm bảo tính tuần hoàn của pha
                new_solution = np.mod(new_solution, 2 * np.pi)
                
                # Đánh giá nghiệm mới
                new_cost = self.problem.objective_function(new_solution)
                new_fitness = self.calculate_fitness(new_cost)
                
                # Tham lam (Greedy Selection)
                if new_fitness > self.fitness[i]:
                    self.foods[i] = new_solution
                    self.fitness[i] = new_fitness
                    self.cost[i] = new_cost
                    self.trial[i] = 0 # Reset trial
                else:
                    self.trial[i] += 1

            # --- GIAI ĐOẠN 2: ONG QUAN SÁT (ONLOOKER BEES) ---
            # Tính xác suất chọn lọc (Eq. 3)
            # Tránh chia cho 0
            sum_fitness = np.sum(self.fitness)
            if sum_fitness == 0:
                prob = np.ones(self.NP) / self.NP
            else:
                prob = self.fitness / sum_fitness
            
            # Ong quan sát chọn nguồn thức ăn dựa trên xác suất (Roulette Wheel)
            # Trong cài đặt này, số ong quan sát = số ong thợ = NP (để đơn giản code)
            for i in range(self.NP):
                # Chọn nguồn thức ăn dựa trên xác suất
                selected_index = np.random.choice(self.NP, p=prob)
                
                # Thực hiện tìm kiếm quanh vùng chọn (Tương tự ong thợ)
                k = np.random.randint(0, self.NP)
                while k == selected_index:
                    k = np.random.randint(0, self.NP)
                    
                phi = np.random.uniform(-1, 1, self.D)
                psi = np.random.uniform(self.psi_min, self.psi_max, self.D)
                
                # GABC Equation
                new_solution = self.foods[selected_index] + \
                               phi * (self.foods[selected_index] - self.foods[k]) + \
                               psi * (self.global_best_params - self.foods[selected_index])
                
                new_solution = np.mod(new_solution, 2 * np.pi)
                
                new_cost = self.problem.objective_function(new_solution)
                new_fitness = self.calculate_fitness(new_cost)
                
                if new_fitness > self.fitness[selected_index]:
                    self.foods[selected_index] = new_solution
                    self.fitness[selected_index] = new_fitness
                    self.cost[selected_index] = new_cost
                    self.trial[selected_index] = 0
                else:
                    self.trial[selected_index] += 1

            # --- Cập nhật Gbest sau mỗi giai đoạn ---
            best_idx = np.argmax(self.fitness)
            if self.cost[best_idx] < self.global_best_cost:
                self.global_best_cost = self.cost[best_idx]
                self.global_best_params = self.foods[best_idx].copy()

            # --- GIAI ĐOẠN 3: ONG TRINH SÁT (SCOUT BEES) ---
            # Kiểm tra giới hạn Limit (Mục 2.2.4)
            for i in range(self.NP):
                if self.trial[i] > self.limit:
                    # Tạo nguồn ngẫu nhiên mới (Eq. 4)
                    self.foods[i] = np.random.uniform(self.lb, self.ub, self.D)
                    new_cost = self.problem.objective_function(self.foods[i])
                    self.fitness[i] = self.calculate_fitness(new_cost)
                    self.cost[i] = new_cost
                    self.trial[i] = 0
            
            # Lưu lịch sử
            self.cost_history.append(self.global_best_cost)
            
            # In tiến trình mỗi 10 vòng lặp
            if (it + 1) % 10 == 0:
                print(f"Cycle {it+1}: Best NMSE = {self.global_best_cost:.6f}")

        return self.global_best_params, self.global_best_cost, self.cost_history

# =============================================================================
# CHƯƠNG TRÌNH CHÍNH
# =============================================================================

if __name__ == "__main__":
    # 1. Khởi tạo bài toán
    # Giả sử D = 50 phần tử metasurface (Trong bài báo có thể lên tới 2000)
    D_param = 50 
    sim_problem = SIM_MIMO_Problem(num_elements=D_param)
    
    # 2. Cấu hình thuật toán GABC
    # Các tham số dựa trên Mục 5.3.3: NP=50, limit cao một chút
    optimizer = GABC_Optimizer(
        problem=sim_problem,
        NP=50,             # Kích thước quần thể
        max_iter=200,      # Số vòng lặp
        limit=100,         # Giới hạn thử nghiệm
        psi_range=(0, 1.5) # Hệ số quan trọng của GABC
    )
    
    # 3. Thực thi
    start_time = time.time()
    best_phases, best_nmse, history = optimizer.run()
    end_time = time.time()
    
    print(f"\n--- KẾT QUẢ ---")
    print(f"Thời gian thực thi: {end_time - start_time:.2f} giây")
    print(f"NMSE tối ưu tìm được: {best_nmse:.8f}")
    
    # 4. Vẽ biểu đồ hội tụ (Tương tự Hình 4 trong báo cáo)
    plt.figure(figsize=(10, 6))
    plt.plot(history, label='GABC (Gbest-guided)', color='red', linewidth=2)
    plt.yscale('log') # Sử dụng thang đo logarit để dễ nhìn độ hội tụ
    plt.title('Biểu đồ hội tụ GABC cho bài toán SIM-MIMO')
    plt.xlabel('Số vòng lặp (Iterations)')
    plt.ylabel('Hàm mục tiêu (NMSE) - Log Scale')
    plt.grid(True, which="both", ls="-")
    plt.legend()
    plt.show()