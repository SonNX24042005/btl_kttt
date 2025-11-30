import numpy as np
import random

class ArtificialBeeColony:
    def __init__(self, obj_func, bounds, n_bees=30, max_iter=1000, limit=50):
        self.obj_func = obj_func
        self.bounds = np.array(bounds)
        self.n_bees = n_bees
        self.max_iter = max_iter
        self.limit = limit
        self.dim = len(bounds) # Số chiều của bài toán
        
        # Một nửa số ong là ong thợ, một nửa là ong quan sát
        self.n_employed = self.n_bees // 2 
        
        # Khởi tạo quần thể ngẫu nhiên 
        self.population = np.zeros((self.n_employed, self.dim))
        for i in range(self.dim):
            self.population[:, i] = np.random.uniform(
                self.bounds[i, 0], self.bounds[i, 1], self.n_employed
            )
            
        # Tính giá trị hàm mục tiêu ban đầu
        self.fitness = np.apply_along_axis(self.calculate_fitness, 1, self.population)
        
        # Mảng theo dõi số lần không cải thiện cho tham số limit
        self.trials = np.zeros(self.n_employed)
        
        # Lưu nghiệm tốt nhất toàn cục
        self.best_solution = self.population[np.argmin(self.fitness)]
        self.best_fitness = np.min(self.fitness)

    def calculate_fitness(self, solution):
        """
        Hàm chuyển đổi giá trị hàm mục tiêu sang độ thích nghi (Fitness).
        Để tránh chia cho 0 hoặc giá trị âm khi tính xác suất.
        """
        val = self.obj_func(solution)
        if val >= 0:
            return 1 / (1 + val)
        else:
            return 1 + abs(val)

    def evaluate_solution(self, solution):
        return self.obj_func(solution)

    def optimize(self):
        """Chạy vòng lặp tối ưu hóa chính"""
        for it in range(self.max_iter):
            
            #ONG THỢ 
            for i in range(self.n_employed):
                self.send_employed_bee(i)

            #ONG QUAN SÁT
            # Tính xác suất chọn nguồn thức ăn dựa trên độ thích nghi
            total_fitness = np.sum(self.fitness)
            if total_fitness == 0:
                probabilities = np.ones(self.n_employed) / self.n_employed
            else:
                probabilities = self.fitness / total_fitness
            
            # Ong quan sát chọn nguồn thức ăn và khai thác
            # Sử dụng Roulette Wheel Selection
            for i in range(self.n_employed):
                # Chọn chỉ số nguồn thức ăn dựa trên xác suất
                selected_index = np.random.choice(np.arange(self.n_employed), p=probabilities)
                self.send_onlooker_bee(selected_index)

            #ONG TRINH SÁT
            # Nếu số lần thử vượt quá limit, bỏ nguồn thức ăn đó 
            max_trials_index = np.argmax(self.trials)
            if self.trials[max_trials_index] > self.limit:
                self.send_scout_bee(max_trials_index)

            # Cập nhật Global Best nếu tìm thấy nghiệm tốt hơn
            current_best_idx = np.argmax(self.fitness) # Max fitness = Min objective
            if self.fitness[current_best_idx] > self.best_fitness:
                self.best_fitness = self.fitness[current_best_idx]
                self.best_solution = self.population[current_best_idx].copy()
                
            # In kết quả mỗi 10 vòng lặp
            if (it + 1) % 10 == 0:
                best_obj_val = self.evaluate_solution(self.best_solution)
                print(f"Iter {it+1}: Best Cost = {best_obj_val:.6f}")

        return self.best_solution, self.evaluate_solution(self.best_solution)

    def send_employed_bee(self, i):
        """Thực hiện phương trình tìm kiếm (1) """
        self.mutate_and_greedy_selection(i)

    def send_onlooker_bee(self, i):
        """Ong quan sát cũng dùng cơ chế tìm kiếm tương tự ong thợ sau khi chọn nguồn"""
        self.mutate_and_greedy_selection(i)

    def send_scout_bee(self, i):
        """
        Khởi tạo lại ngẫu nhiên nguồn thức ăn đã cạn kiệt.
        """
        for j in range(self.dim):
            self.population[i, j] = np.random.uniform(self.bounds[j, 0], self.bounds[j, 1])
        
        self.fitness[i] = self.calculate_fitness(self.population[i])
        self.trials[i] = 0 # Reset bộ đếm

    def mutate_and_greedy_selection(self, i):
        """
        Hàm thực hiện đột biến và chọn lọc tham lam.
        """
        # Chọn ngẫu nhiên một nguồn thức ăn khác k (k != i)
        candidates = list(range(self.n_employed))
        candidates.remove(i)
        k = random.choice(candidates)
        
        # Chọn ngẫu nhiên một chiều j 
        j = np.random.randint(0, self.dim)
        
        # Phi là số ngẫu nhiên trong khoảng [-1, 1]
        phi = np.random.uniform(-1, 1)
        
        # Tạo giải pháp mới v_ij
        new_solution = self.population[i].copy()
        new_solution[j] = self.population[i, j] + phi * (self.population[i, j] - self.population[k, j])
        
        # Đảm bảo nghiệm mới nằm trong biên
        new_solution[j] = np.clip(new_solution[j], self.bounds[j, 0], self.bounds[j, 1])
        
        # Đánh giá fitness của giải pháp mới
        new_fitness = self.calculate_fitness(new_solution)
        
        # Cơ chế Greedy Selection: Nếu tốt hơn thì cập nhật, ngược lại tăng biến đếm trials
        if new_fitness > self.fitness[i]:
            self.population[i] = new_solution
            self.fitness[i] = new_fitness
            self.trials[i] = 0
        else:
            self.trials[i] += 1

if __name__ == "__main__":
    # Định nghĩa hàm mục tiêu
    def sphere_function(x):
        return np.sum(x**2)

    # Cấu hình bài toán
    dim = 5
    bounds = [(-100, 100)] * dim # Giới hạn tìm kiếm từ -100 đến 100
    
    # Khởi tạo và chạy thuật toán
    print("Bắt đầu tối ưu hóa hàm Sphere với thuật toán ABC")
    abc = ArtificialBeeColony(
        obj_func=sphere_function, 
        bounds=bounds, 
        n_bees=40,   # Tổng số ong
        max_iter=500, # Số vòng lặp
        limit=20      # Giới hạn thử
    )
    
    best_sol, best_val = abc.optimize()
    
    print("\nKẾT QUẢ:")
    print(f"Nghiệm tối ưu tìm được: {best_sol}")
    print(f"Giá trị hàm mục tiêu: {best_val}")