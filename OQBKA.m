% function [Best_Fitness_BKA, Best_Pos_BKA, Convergence_curve] = OQBKA(pop, T, lb, ub, dim, fobj)
%     %% ----------------初始化种群-----------------% 
%     p = 0.9; r = rand;
%     XPos = initialization(pop, dim, ub, lb); % Initial population
%     for i = 1:pop
%         XFit(i) = fobj(XPos(i, :));
%     end
%     Convergence_curve = zeros(1, T);
%     
%     %% -------------------开始迭代------------------------------------%
%     for t = 1:T
%         [~, sorted_indexes] = sort(XFit);
%         XLeader_Pos = XPos(sorted_indexes(1), :);
%         XLeader_Fit = XFit(sorted_indexes(1));
%         
%         %% ------------------攻击行为-------------------%
%         for i = 1:pop
%             n = 0.05 / (1 + t);  % 更平缓的衰减策略
%             if p < r
%                 XPosNew(i, :) = XPos(i, :) + n .* (1 + sin(r)) .* XPos(i, :);
%             else
%                 XPosNew(i, :) = XPos(i, :) .* (n * (2 * rand(1, dim) - 1) + 1);
%             end
%             XPosNew(i, :) = max(XPosNew(i, :), lb); XPosNew(i, :) = min(XPosNew(i, :), ub); % Boundary checking
%             
%             %% ------------ 选择最佳适应度值--------------%
%             XFit_New(i) = fobj(XPosNew(i, :));
%             if XFit_New(i) < XFit(i)
%                 XPos(i, :) = XPosNew(i, :);
%                 XFit(i) = XFit_New(i);
%             end
%             
%             %% ------------ 迁移行为（修改部分）--------------%
%             G = randn(1, dim); % 高斯随机数
%             if XFit(i) < XLeader_Fit
%                 XNew = XPos(i, :) + G .* (XPos(i, :) - XLeader_Pos);
%             else
%                 m = 0.5 + (1.5 - 0.5) * rand;
%                 XNew = XPos(i, :) + G .* (XLeader_Pos - m * XPos(i, :));
%             end
% 
%         
%             % 适应度计算与选择
%             XNew = max(min(XNew, ub), lb);
%             XFit_New = fobj(XNew);
%             if XFit_New < XFit(i)
%                 XPos(i, :) = XNew;
%                 XFit(i) = XFit_New;
%             end
%             
%             %% ----------- 基于透镜成像的反向学习策略 -----------%
%             q = 10 * (1 - 2 * (t / T)^2);
%             MRU(i, :) = (ub + lb) / 2 + (ub + lb) / (2 * q) - XPos(i, :) / q;
%             MRU(i, :) = max(MRU(i, :), lb);
%             MRU(i, :) = min(MRU(i, :), ub);
%             
%             MRU_Fit(i) = fobj(MRU(i, :));
%             if MRU_Fit(i) < XFit(i)
%                 XPos(i, :) = MRU(i, :);
%                 XFit(i) = MRU_Fit(i);
%             end
%         end
%         
%         %% ----------- 仅在后期触发局部优化 -------------%
% 
%         %% ------------- 使用 L-BFGS 对最优个体进行局部优化 ------------- %
%            if t > 0.7 * T  % 仅在后期进行局部优化
%             K = min(5, pop);  % 优化前 5 个最优个体
%             options = optimoptions('fminunc', 'Algorithm', 'quasi-newton', ...
%                 'MaxIterations', 20, 'TolFun', 1e-6, 'Display', 'off');
%         
%             [~, sorted_indexes] = sort(XFit);
%             top_indexes = sorted_indexes(1:K);
%         
%             for idx = 1:K
%                 i = top_indexes(idx);
%                 [X_LBFGS, Fit_LBFGS] = fminunc(fobj, XPos(i, :), options);
%                 
%                 if Fit_LBFGS < XFit(i)
%                     XPos(i, :) = X_LBFGS;
%                     XFit(i) = Fit_LBFGS;
%                 end
%             end
%           end   
%         
%         %% 重新选择最优解
%         [Best_Fitness_BKA, best_idx] = min(XFit);
%         Best_Pos_BKA = XPos(best_idx, :);
%         Convergence_curve(t) = Best_Fitness_BKA;
%     end
% end
function [Best_Fitness_BKA, Best_Pos_BKA, Convergence_curve, X_pop_history] = OQBKA(pop, T, lb, ub, dim, fobj,k)

    %% ----------------初始化种群-----------------% 
    p = 0.9; 
    r = rand;

    XPos = initialization(pop, dim, ub, lb); 
    XFit = zeros(pop, 1);

    for i = 1:pop
        XFit(i) = fobj(XPos(i, :));
    end

    Convergence_curve = zeros(1, T);

    % === 新增：记录每一代种群 ===
    X_pop_history = cell(T, 1);
    
    %% -------------------开始迭代------------------------------------%
    for t = 1:T

        % --- 排序确定当前领头个体 ---
        [XFit, sorted_indexes] = sort(XFit);
        XPos = XPos(sorted_indexes, :);

        XLeader_Pos = XPos(1, :);
        XLeader_Fit = XFit(1);
        
        %% ------------------攻击 + 迁移 + 反向学习 -------------------
        for i = 1:pop
            
            %% ====== 攻击行为 ======
            n = 0.05 / (1 + t);  
            if p < r
                XPosNew = XPos(i, :) + n .* (1 + sin(r)) .* XPos(i, :);
            else
                XPosNew = XPos(i, :) .* (n * (2 * rand(1, dim) - 1) + 1);
            end
            
            XPosNew = max(min(XPosNew, ub), lb);
            fit_new = fobj(XPosNew);

            if fit_new < XFit(i)
                XPos(i, :) = XPosNew;
                XFit(i) = fit_new;
            end
            
            %% ====== 迁移行为（含高斯扰动） ======
            G = randn(1, dim);
            if XFit(i) < XLeader_Fit
                XNew = XPos(i, :) + G .* (XPos(i, :) - XLeader_Pos);
            else
                m = 0.5 + (1.5 - 0.5) * rand;
                XNew = XPos(i, :) + G .* (XLeader_Pos - m * XPos(i, :));
            end
            
            XNew = max(min(XNew, ub), lb);
            fit_new = fobj(XNew);

            if fit_new < XFit(i)
                XPos(i, :) = XNew;
                XFit(i) = fit_new;
            end
            
            %% ====== 透镜反向学习（MRU策略） ======
            q = 10 * (1 - 2 * (t / T)^2);
            MRU = (ub + lb) / 2 + (ub + lb) / (2 * q) - XPos(i, :) / q;

            MRU = max(min(MRU, ub), lb);
            fit_new = fobj(MRU);

            if fit_new < XFit(i)
                XPos(i, :) = MRU;
                XFit(i) = fit_new;
            end
        end
        
        %% ------- 仅后期执行 L-BFGS 局部搜```````````````````````索 -------
        if t > k * T  

            K = min(5, pop);
            options = optimoptions('fminunc', 'Algorithm', 'quasi-newton', ...
                'MaxIterations', 20, 'TolFun', 1e-6, 'Display', 'off');

            [~, sorted_indexes] = sort(XFit);
            top_idx = sorted_indexes(1:K);

            for k = 1:K
                i = top_idx(k);
                [x_lbfgs, fit_lbfgs] = fminunc(fobj, XPos(i, :), options);

                if fit_lbfgs < XFit(i)
                    XPos(i, :) = x_lbfgs;
                    XFit(i) = fit_lbfgs;
                end
            end
        end

        %% ------- 更新最优解 -------
        [Best_Fitness_BKA, best_idx] = min(XFit);
        Best_Pos_BKA = XPos(best_idx, :);
        Convergence_curve(t) = Best_Fitness_BKA;

        % === 新增：保存本代种群 ===
        X_pop_history{t} = XPos;
    end
end
