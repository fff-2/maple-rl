# 참고 문헌

나중에 논문으로 정리할 때 쓰려고 모은 목록입니다. 새 자료를 참고할 때마다 여기에 추가하고, 본문에서는 해당 절에 짧게만 적습니다. 제목, 첫 저자, 연도(처음 올라온 해)는 arXiv에서 가져왔습니다.

'읽은 정도'는 이렇게 나눴습니다.

- 본문 일부: 관련 부분이나 표를 원문에서 확인했습니다.
- 요약·검색: 초록이나 검색 요약만 봤습니다. 수치를 인용하려면 먼저 원문을 확인해야 합니다.
- 출처: 지금 쓰는 방법의 원래 논문입니다. 이번 작업에서 원문을 따로 읽지는 않았습니다.

'쓴 곳'은 보고서의 절 번호이고, 어느 파일인지는 [실험 목록](README.md#3-실험)에서 찾을 수 있습니다. `-`는 조사하면서 찾았지만 본문에는 쓰지 않은 자료입니다.

## 지금 쓰는 방법의 원래 논문

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) | John Schulman 외, 2017 | PPO. 학습 알고리즘 | 출처 | 전체 |
| [A Closer Look at Invalid Action Masking in Policy Gradient Algorithms](https://arxiv.org/abs/2006.14171) | Shengyi Huang 외, 2020 | 할 수 없는 행동 막기(MaskablePPO) | 출처 | 전체 |
| [High-Dimensional Continuous Control Using Generalized Advantage Estimation](https://arxiv.org/abs/1506.02438) | John Schulman 외, 2015 | GAE. 이득 계산 | 출처 | 전체 |
| [Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation](https://arxiv.org/abs/1406.1078) | Kyunghyun Cho 외, 2014 | GRU. `memory.py` | 출처 | 3.25 |
| [A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning](https://arxiv.org/abs/1011.0686) | Stephane Ross 외, 2010 | DAgger. 배우는 정책이 만난 장면에서 답을 배우는 방법. `grow.py`, `expert.py` | 출처 | 3.12, 3.28 |
| [Thinking Fast and Slow with Deep Learning and Tree Search](https://arxiv.org/abs/1705.08439) | Thomas Anthony 외, 2017 | Expert iteration. 몇 초 앞을 미리 돌려 보고 찾은 답을 가르치는 과정을 반복. `expert.py` | 출처 | 3.28 |
| [Maximum a Posteriori Policy Optimisation](https://arxiv.org/abs/1806.06920) | Abbas Abdolmaleki 외, 2018 | MPO. 실패한 두 번째 방식(`x_a_drift`)의 식과 비슷한 방법 | 출처 | 3.28 |

## 가르치기와 이어 학습

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Kickstarting Deep Reinforcement Learning](https://arxiv.org/abs/1803.03835) | Simon Schmitt 외, 2018 | Kickstarting. RL 손실에 선생님을 따라 하는 항을 섞고 점점 줄임. 스텝은 약 10배 적게 들고 최종 성적은 42% 높음. 섞는 세기는 전체의 10~20%에서 0으로 줄일 때 가장 좋았음 | 본문 일부 | 3.29, 3.44 |
| [Learning Complex Dexterous Manipulation with Deep Reinforcement Learning and Demonstrations](https://arxiv.org/abs/1709.10087) | Aravind Rajeswaran 외, 2017 | DAPG. 시연을 따라 하는 항을 정책 기울기에 더하고 반복마다 0.95배로 줄임 | 본문 일부 | 3.44 |
| [Overcoming Exploration in Reinforcement Learning with Demonstrations](https://arxiv.org/abs/1709.10089) | Ashvin Nair 외, 2017 | 가치망이 시연이 낫다고 할 때만 따라 하고(Q-filter), 시연 중간 상태에서 시작 | 본문 일부 | 3.44 |
| [Jump-Start Reinforcement Learning](https://arxiv.org/abs/2204.02372) | Ikechukwu Uchendu 외, 2022 | JSRL. 앞부분은 길잡이 정책이 하고 배우는 정책이 이어받음. 이어받는 시점을 점점 앞당김 | 본문 일부 | 3.44 |
| [Temporally-Extended ε-Greedy Exploration](https://arxiv.org/abs/2006.01782) | Will Dabney 외, 2021 | 고른 탐험 행동을 무작위 길이만큼 이어서 함. 이어진 행동이 필요한 과제의 탐험에 도움 | 검색 요약 | 3.46 |
| [Solving Rubik's Cube with a Robot Hand](https://arxiv.org/abs/1910.07113) | OpenAI 외, 2019 | 무작위 폭을 성적에 따라 자동으로 넓히는 ADR. 고정 폭보다 빨리 목표에 도달 | 본문 일부 | 3.45 |
| [Transient Non-Stationarity and Generalisation in Deep Reinforcement Learning](https://arxiv.org/abs/2006.05826) | Maximilian Igl 외, 2021 | ITER. 새 신경망에 주기적으로 옮겨 담아, 예전 분포의 흔적이 일반화를 해치지 않게 함 | 검색 요약 | 3.45 |
| [PIRLNav: Pretraining with Imitation and RL Finetuning for ObjectNav](https://arxiv.org/abs/2301.07302) | Ram Ramrakhya 외, 2023 | PIRLNav. 모방 뒤 PPO에 KL 항을 넣고 점점 줄임 | 요약·검색 | 3.29 |
| [Fine-tuning Reinforcement Learning Models is Secretly a Forgetting Mitigation Problem](https://arxiv.org/abs/2402.02868) | Maciej Wołczyk 외, 2024 | 이어 학습할 때 잊는 문제. NetHack에서 5천 점대 → 1만 점대 | 요약·검색 | 3.29, 3.43 |
| [Proximal Policy Distillation](https://arxiv.org/abs/2407.15134) | Giacomo Spigler, 2024 | Proximal Policy Distillation. 큰 학생은 선생님의 1.04~1.10배 | 본문 일부 | 3.11 |
| [Reincarnating Reinforcement Learning: Reusing Prior Computation to Accelerate Progress](https://arxiv.org/abs/2206.01626) | Rishabh Agarwal 외, 2022 | 예전 모델을 다시 쓰는 강화학습(Reincarnating RL) | 요약·검색 | - |
| [Net2Net: Accelerating Learning via Knowledge Transfer](https://arxiv.org/abs/1511.05641) | Tianqi Chen 외, 2015 | Net2Net. 실력을 유지하며 신경망 키우기 | 요약·검색 | - |
| [Growing with Experience: Growing Neural Networks in Deep Reinforcement Learning](https://arxiv.org/abs/2506.11706) | Lukas Fehring 외, 2025 | 학습 도중 신경망 키우기 | 요약·검색 | - |
| [Phasic Policy Gradient](https://arxiv.org/abs/2009.04416) | Karl Cobbe 외, 2020 | PPO 단계와 보조 단계를 나누고, 보조 단계에서는 원래 정책과의 KL로 묶음. 너무 자주 하면 나빠짐 | 본문 일부 | 3.52절 |
| [Policy improvement by planning with Gumbel (Gumbel MuZero)](https://object.cloud.sdsc.edu/v1/AUTH_da4962d3368042ac8337e2dfdd3e7bf3/ml-papers-txt/ICLR/2022/policy_improvement_by_planning_with_gumbel__15d5fc26.txt) | Ivo Danihelka 외, 2022 | 적은 탐색으로도 정책이 나아지게 하는 부드러운 목표식 | 본문 일부 | 3.52절 |
| [Guided Policy Optimization under Partial Observability](https://arxiv.org/abs/2505.15418) | 2025 | 볼 수 없는 정보를 쓰는 선생님을 따라 하면 나빠질 수 있어 KL로 묶음 | 본문 일부 | 3.52절 |
| [Rollout Sampling Approximate Policy Iteration](https://arxiv.org/abs/0805.2015) | Christos Dimitrakakis 외, 2008 | 미리 돌려 보는 표본을 필요한 장면에 몰아 쓰기 | 초록만 | 3.52절 |

## PPO가 멈추는 이유와 설정

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Preventing Learning Stagnation in PPO by Scaling to 1 Million Parallel Environments](https://arxiv.org/abs/2603.06009) | Michael Beukman 외, 2026 | 자료의 잡음에 비해 정책이 크게 바뀌어서 학습이 멈춘다고 봄. 환경 수를 늘리라고 권함 | 본문 일부 | 3.9, 3.11 |
| [Beyond the Boundaries of Proximal Policy Optimization](https://arxiv.org/abs/2411.00666) | Charlie B. Tan 외, 2024 | 업데이트에 배율을 곱함. 5~10% 나아진 환경이 있음 | 본문 일부 | 3.9 |
| [Stop Regressing: Training Value Functions via Classification for Scalable Deep RL](https://arxiv.org/abs/2403.03950) | Jesse Farebrother 외, 2024 | 가치를 회귀 대신 분류로 배움 | 본문 일부 | 3.9 |
| [What Matters In On-Policy Reinforcement Learning? A Large-Scale Empirical Study](https://arxiv.org/abs/2006.05990) | Marcin Andrychowicz 외, 2020 | PPO 설정을 크게 비교 | 요약·검색 | - |
| [The Impact of On-Policy Parallelized Data Collection on Deep Reinforcement Learning Networks](https://arxiv.org/abs/2506.03404) | Walter Mayor 외, 2025 | 병렬 환경 수의 영향 | 요약·검색 | - |
| [Reward Scale Robustness for Proximal Policy Optimization via DreamerV3 Tricks](https://arxiv.org/abs/2310.17805) | Ryan Sullivan 외, 2023 | 보상 크기에 덜 민감한 PPO | 요약·검색 | - |

## 신경망의 크기와 구조

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [SimBa: Simplicity Bias for Scaling Up Parameters in Deep Reinforcement Learning](https://arxiv.org/abs/2410.09754) | Hojoon Lee 외, 2024 | SimBa. LayerNorm의 효과가 큼 | 본문 일부 | 3.11 |
| [Craftax: A Lightning-Fast Benchmark for Open-Ended Reinforcement Learning](https://arxiv.org/abs/2402.16801) | Michael Matthews 외, 2024 | Craftax. PPO 기준선 512×4 | 본문 일부 | 3.11 |
| [Bigger, Regularized, Optimistic: scaling for compute and sample-efficient continuous control](https://arxiv.org/abs/2405.16158) | Michal Nauman 외, 2024 | 가치망 키우기(BRO) | 요약·검색 | - |
| [Hyperspherical Normalization for Scalable Deep Reinforcement Learning](https://arxiv.org/abs/2502.15280) | Hojoon Lee 외, 2025 | SimBa의 다음 방법 | 요약·검색 | - |
| [1000 Layer Networks for Self-Supervised RL: Scaling Depth Can Enable New Goal-Reaching Capabilities](https://arxiv.org/abs/2503.14858) | Kevin Wang 외, 2025 | 아주 깊은 신경망 | 요약·검색 | - |

## 여러 모델의 평균과 다양성

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Towards Applicable Reinforcement Learning: Improving the Generalization and Sample Efficiency with Policy Ensemble](https://arxiv.org/abs/2205.09284) | Zhengyu Yang 외, 2022 | EPPO. PPO 앙상블에 다양성 항 | 요약·검색 | 3.12 |
| [The Curse of Diversity in Ensemble-Based Exploration](https://arxiv.org/abs/2405.04342) | Zhixuan Lin 외, 2024 | 자료를 나눠 배우면 각자는 약해질 수 있음 | 요약·검색 | 3.12 |
| [Rethinking Policy Diversity in Ensemble Policy Gradient in Large-Scale Reinforcement Learning](https://arxiv.org/abs/2603.01741) | Naoki Shitanda 외, 2026 | 다양성이 지나치면 해로움 | 요약·검색 | 3.12 |
| [Effective Diversity in Population Based Reinforcement Learning](https://arxiv.org/abs/2002.00632) | Jack Parker-Holder 외, 2020 | 집단 학습의 다양성 | 요약·검색 | - |

## 보상 설계

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Policy Invariance Is Not Learning Invariance: Potential-Based Reward Shaping for Navigation with a Limited View](https://arxiv.org/abs/2611.30492) | Nodirjon Khabibullaev 외, 2026 | PBRS를 PPO에 쓰면 배우는 방향이 거의 바뀌지 않음(Remark 1). PBRS가 아닌 보너스는 20번 모두 실패 | 본문 일부 | 3.18 |
| [Bootstrapped Reward Shaping](https://arxiv.org/abs/2501.00989) | Jacob Adamczyk 외, 2025 | BSRS. 배우는 중인 가치를 상태 점수로 씀 | 요약·검색 | 3.18 |
| [Improving the Effectiveness of Potential-Based Reward Shaping in Reinforcement Learning](https://arxiv.org/abs/2502.01307) | Henrik Müller 외, 2025 | PBRS를 더 잘 쓰는 법 | 본문 일부 | 3.47 |
| [Potential-Guided Policy Optimization](https://arxiv.org/abs/2609.02236) | 2026 (저자 확인 못 함) | PGPO. 실패의 끝 보상을 크게 깎으면 성공률이 떨어졌다는 진단 실험 | 검색 요약. 인용 전 확인 필요 | 3.47 |
| [Incentivizing Safer Actions in Policy Optimization for Constrained RL](https://arxiv.org/abs/2509.09208) | 2025, IJCAI (저자 확인 못 함) | IP3O. 위험 회피가 지나치면 목표를 이루지 못함. 한계에 가까울수록 커지는 벌점 | 요약 | 3.47 |
| [A Unified Framework for Dynamic Reward Shaping in Reinforcement Learning](https://arxiv.org/abs/2608.08158) | Fouad Bahrpeyma, 2026 | 동적 보상 설계의 정리 | 요약·검색 | - |

## 기억

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [POPGym: Benchmarking Partially Observable Reinforcement Learning](https://arxiv.org/abs/2303.01859) | Steven Morad 외, 2023 | POPGym. 기억 방식 13가지 가운데 GRU가 평균 가장 높음(0.349) | 본문 일부 | 3.26 |
| [RLBenchNet: The Right Network for the Right Reinforcement Learning Task](https://arxiv.org/abs/2505.15040) | Ivan Smirnov 외, 2025 | RLBenchNet. 긴 기억 과제에서는 트랜스포머와 Mamba-2가 GRU보다 나음 | 본문 일부 | 3.26 |
| [Memory Gym: Towards Endless Tasks to Benchmark Memory Capabilities of Agents](https://arxiv.org/abs/2309.17207) | Marco Pleines 외, 2023 | Memory Gym. 끝없는 과제에서는 GRU가 트랜스포머보다 나음 | 본문 일부 | 3.26 |
| [When Do Transformers Shine in RL? Decoupling Memory from Credit Assignment](https://arxiv.org/abs/2307.03864) | Tianwei Ni 외, 2023 | 트랜스포머는 오래 기억하지만 먼 보상을 원인과 연결하는 능력은 늘지 않음 | 본문 일부 | 3.26 |
| [Structured State Space Models for In-Context Reinforcement Learning](https://arxiv.org/abs/2303.03982) | Chris Lu 외, 2023 | S5 기반 기억. GRU와 비슷하고 5~6배 빠름 | 본문 일부 | 3.26 |
| [Recurrent Model-Free RL Can Be a Strong Baseline for Many POMDPs](https://arxiv.org/abs/2110.05038) | Tianwei Ni 외, 2021 | 순환 신경망의 길이는 과제마다 다름. 정책과 가치를 나누는 편이 나음 | 본문 일부 | 3.26 |
| [Generalization, Mayhems and Limits in Recurrent Proximal Policy Optimization](https://arxiv.org/abs/2205.11104) | Marco Pleines 외, 2022 | 순환 PPO. 낡은 기억 상태를 다시 계산해도 이득이 거의 없음 | 본문 일부 | 3.26 |
| [Recurrent Reinforcement Learning with Memoroids](https://arxiv.org/abs/2402.09900) | Steven Morad 외, 2024 | 나눠 배우는 구간이 길수록 나음 | 본문 일부 | 3.26 |
| [Unbiased Asymmetric Reinforcement Learning under Partial Observability](https://arxiv.org/abs/2105.11674) | Andrea Baisero 외, 2021 | 학습 때만 숨은 상태를 보는 가치망의 치우침 | 본문 일부 | 3.26 |
| [Informed Asymmetric Actor-Critic: Leveraging Privileged Signals Beyond Full-State Access](https://arxiv.org/abs/2509.26000) | Daniel Ebi 외, 2025 | 숨은 정보를 일부만 쓰는 가치망 | 요약·검색 | - |
| [Does Learning Recurrent Networks Matter in Partially Observable RL?](https://arxiv.org/abs/2610.13197) | Zekang Wang 외, 2026 | 순환 신경망을 꼭 배워야 하는지 | 요약·검색 | - |
| [An Empirical Study on the Power of Future Prediction in Partially Observable Environments](https://arxiv.org/abs/2402.07102) | Jeongyeol Kwon 외, 2024 | 앞으로 일어날 일의 예측을 보조로 배우기 | 요약·검색 | - |

## 되감기와 연습할 장면 고르기

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Credit Assignment with Resets in Language Model Reasoning](https://arxiv.org/abs/2605.25507) | Samanta 외, 2026 | 더 나은 행동이 있는 상태에서만 되감기. 언어 모델에서 나온 결과이고, 그 상태를 찾는 정확도가 병목이라고 함 | 본문 일부 | 3.30 |
| [RICE: Breaking Through the Training Bottlenecks of Reinforcement Learning with Explanation](https://arxiv.org/abs/2405.03064) | Cheng 외, 2024 | 결과를 좌우한 상태와 처음 상태를 섞어서 시작. 비율은 0.25~0.5가 좋고 0과 1은 나빴음 | 본문 일부 (비율은 요약) | 3.30 |
| [Grounding Aleatoric Uncertainty for Unsupervised Environment Design](https://arxiv.org/abs/2207.05219) | Minqi Jiang 외, 2022 | SAMPLR. 고른 장면으로만 배우면 운의 분포가 달라져 생기는 치우침을 보정 | 본문 일부 | 3.30 |
| [Prioritized Level Replay](https://arxiv.org/abs/2010.03934) | Minqi Jiang 외, 2020 | TD-error(GAE 절댓값의 평균)가 큰 단계를 다시 연습. 오래 안 본 단계를 10~30% 섞음 | 본문 일부 | 3.48 |
| [Symmetry Considerations for Learning Task Symmetric Robot Policies](https://arxiv.org/abs/2403.04359) | Mittal 외, 2024 | 좌우를 뒤집은 자료를 PPO에 섞기. 확률 비율의 분모에는 원래 고른 행동의 확률을 씀. 처음 정책이 한쪽으로 치우치면 효과가 줄어듦 | 본문 일부 | 3.48 |
| [On Learning Symmetric Locomotion](https://www.cs.ubc.ca/~van/papers/2019-MIG-symmetry/2019-MIG-symmetry.pdf) | Abdolhosseini 외, 2019 | 대칭을 넣는 네 방법 비교. 학습 속도에 일관된 이득은 없었음 | 본문 일부 | 3.48 |
| [Can Agents Run Relay Race with Strangers?](https://par.nsf.gov/servlets/purl/10498351) | Lan 외, ICLR 2023 | 잘 배운 정책도 남이 만든 중간 상태에서 시작하면 크게 실패함. 시작 상태를 넓히는 근거 | 초록과 서론 | 3.48 |
| [Multi-task curriculum learning in a complex, visual, hard-exploration domain: Minecraft](https://arxiv.org/abs/2106.14876) | Kanitscheider 외, 2021 | 성공률의 빠른 평균과 느린 평균의 차이(학습 진척도)로 연습할 과제를 고름. `--focus-progress`의 바탕이 된 생각 | 본문 일부 | 3.48 |
| [No Regrets: Investigating and Improving Regret Approximations for Curriculum Discovery](https://arxiv.org/abs/2408.15099) | Rutherford 외, 2024 | 흔히 쓰는 점수는 배울 거리를 나타내지 못하고 성공률을 따라감. 성공률 p로 계산한 p(1-p)를 씀 | 본문 일부 | 3.30 |

## 게임 AI

| 제목 | 저자, 연도 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|---|
| [Dota 2 with Large Scale Deep Reinforcement Learning](https://arxiv.org/abs/1912.06680) | OpenAI 외, 2019 | OpenAI Five. LSTM 4096칸, 16스텝씩 나눠 배움 | 본문 일부 | 3.26 |
| [Zero-Search Reinforcement Learning for Slay the Spire 2 with Failure-Driven Restarts](https://arxiv.org/abs/2611.12088) | Xiangqin Chen 외, 2026 | Slay the Spire 2. 진 곳에서 다시 시작하는 연습 | 본문 일부 | 3.9, 3.11 |
| [DSLE: A Learning Environment for Dark Souls Boss Encounters](https://arxiv.org/abs/2608.09902) | Derin Gezgin 외, 2026 | DSLE. 다크 소울 보스전 환경 | 요약·검색 | - |
| [For How Long Should We Be Punching? Learning Action Duration in Fighting Games](https://arxiv.org/abs/2605.20911) | Hoang Hai Nguyen 외, 2026 | 격투 게임의 행동 길이. 고정 간격보다 낫지 않음 | 본문 일부 | 3.9 |
| [Creating Pro-Level AI for a Real-Time Fighting Game Using Deep Reinforcement Learning](https://arxiv.org/abs/1904.03821) | Inseok Oh 외, 2019 | 실시간 격투 게임에서 프로 수준의 AI | 요약·검색 | 3.43 |
| [PufferLib: Making Reinforcement Learning Libraries and Environments Play Nice](https://arxiv.org/abs/2406.12905) | Joseph Suarez, 2024 | PufferLib. 빠른 학습 환경 | 요약·검색 | - |
| [Proximal Curriculum with Task Correlations for Deep Reinforcement Learning](https://arxiv.org/abs/2405.02481) | Tzannetos 외, 2024 | 목표 난이도를 향해 중간 난이도를 고르면 목표만 배우기나 고르게 섞기보다 나았음 | 본문(요약 도구) | 3.34 |
| [On the Benefit of Optimal Transport for Curriculum Reinforcement Learning](https://arxiv.org/abs/2309.14091) | Klink 외, 2023 | 난이도를 점진적으로 옮기면 여러 시드에서 꾸준히 성공 | 본문 일부(요약 도구) | 3.34 |
| [Learning Montezuma's Revenge from a Single Demonstration](https://arxiv.org/abs/1812.03381) | Salimans 외, 2018 | 시연의 끝에서 시작해 성공률이 오르면 시작점을 앞으로 옮김 | 초록 | 3.34, 3.43 |
| [Direct Behavior Specification via Constrained Reinforcement Learning](https://arxiv.org/abs/2112.12228) | Julien Roy 외, 2021 | 행동 조건을 고정 벌점으로 맞추기는 어려움. 한도를 정하고 배수를 자동으로 조절. 벌점이 빗나가면 쓸 후보 | 본문 일부(하위 에이전트) | 3.43 |
| [Responsive Safety in Reinforcement Learning by PID Lagrangian Methods](https://arxiv.org/abs/2007.03964) | Adam Stooke 외, 2020 | 자동으로 조절하는 배수가 진동하는 것을 줄임 | 검색 요약 | 3.43 |
| [Reverse Curriculum Generation for Reinforcement Learning](https://arxiv.org/abs/1707.05300) | Carlos Florensa 외, 2017 | 성공률 10~90%인 시작만 쓰고 예전 시작도 섞음. 목숨 연습이 쉬운 단계를 남기는 근거 | 본문 일부(하위 에이전트) | 3.43 |
| [RUDDER: Return Decomposition for Delayed Rewards](https://arxiv.org/abs/1806.07857) | Arjona-Medina 외, 2018 | 늦은 보상을 원인이 된 행동에 나눠 줌 | 초록·검색 | 3.34 |
| [What Can Grokking Teach Us About Learning Under Nonstationarity?](https://arxiv.org/abs/2507.20057) | Lyle 외, 2025 | 학습률을 올렸다 내리면 대체로 최종 점수가 높음(DQN 계열) | 본문 일부 | 3.34 |
| [A Study of Plasticity Loss in On-Policy Deep Reinforcement Learning](https://arxiv.org/abs/2405.19153) | Juliani 외, 2024 | PPO도 분포가 바뀌면 새로 배우는 능력이 줄어듦 | 본문(요약 도구) | 3.34 |
| [Fast TRAC](https://arxiv.org/abs/2405.16642) | 첫 저자 미확인, 2024 | Adam을 쓴 PPO가 분포 변화 뒤 회복하지 못한 사례 | 검색 | 3.34 |

## arXiv 밖의 자료

| 자료 | 내용과 쓰임 | 읽은 정도 | 쓴 곳 |
|---|---|---|---|
| Ng, Harada, Russell, Policy Invariance Under Reward Transformations, ICML 1999 | PBRS의 원래 논문 | 출처 | 3.18 |
| Grześ, Reward Shaping in Episodic Reinforcement Learning, AAMAS 2017 | 전투가 끝날 때 상태 점수는 0이어야 함 | 출처 | 3.18 |
| [Recurrent Experience Replay in Distributed RL (R2D2)](https://openreview.net/references/pdf?id=Hy7PKCFCQ) | 저장한 기억 상태와 앞부분 다시 돌리기 | 본문 일부 | 3.26 |
| [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details) | 순환 PPO의 구현 규칙 | 본문 일부 | 3.26 |
| [tscmoo/pluto](https://github.com/tscmoo/pluto) | 스타크래프트 AI의 공식 저장소(실행 파일과 설명) | 전체 | 3.24 |
| [hwkim3330/pluto-re](https://github.com/hwkim3330/pluto-re) | Pluto를 제3자가 분석한 기록. 개발자가 확인한 내용은 아님 | 본문 일부 | 3.24, 3.26 |
| [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), [sb3-contrib](https://github.com/Stable-Baselines-Team/stable-baselines3-contrib) | 학습에 쓰는 라이브러리 | 사용 중 | 전체 |

## 신경망 구조: CNN, 물체별 처리, 크기 (3.51절)

| 자료 | 무엇을 봤나 | 확인한 정도 |
|---|---|---|
| [CURL: Contrastive Unsupervised Representations for RL](https://arxiv.org/abs/2004.04136) | 같은 과제를 화면으로만 배우면 숫자 상태로 배울 때보다 크게 뒤짐 | 본문 일부 |
| [TinyLidarNet](https://arxiv.org/abs/2410.07447) | 271~1,081칸 라이다 줄에서 1차원 CNN이 MLP보다 나음(모방 학습) | 본문 일부 |
| [HU2NUT (보행자 사이 로봇 이동)](https://arxiv.org/abs/2612.12609) | 라이다 한 장은 MLP도 95.6%, 여섯 장을 쌓으면 CNN만 배움(PPO) | 본문 일부 |
| [Architecture Is All You Need](https://arxiv.org/abs/2510.14947) | 11×11 높이 지도에서 CNN과 MLP가 대체로 비슷함 | 본문 일부 |
| [Towards Optimally Decentralized Multi-Robot Collision Avoidance via Deep RL (Long 외)](https://arxiv.org/abs/1709.10082) | PPO와 1차원 CNN을 쓴 로봇 회피. MLP와의 비교는 없음 | 본문 일부 |
| [Robot Navigation with Map-Based DRL](https://arxiv.org/abs/2002.04349) | 몸 둘레 지도와 2차원 CNN. 알고리즘도 함께 달라 비교가 섞임 | 본문 일부 |
| [Learning Obstacle Representations for Neural Motion Planning](https://arxiv.org/abs/2008.11174) | 격자 CNN 44.5%, 점 집합 신경망 83~99.5%. 격자는 경계가 뭉개짐 | 본문 일부 |
| [NavRep](https://arxiv.org/abs/2012.04406) | 라이다를 CNN으로 배운 쪽이 정확한 위치를 받은 쪽을 넘지 못함 | 본문 일부 |
| [Teacher-student curriculum learning for RL](https://arxiv.org/abs/2210.17368) | 25×25 격자 PPO. CNN이 어려운 데서 낫지만 MLP가 덜 흔들림 | 본문 일부 |
| [On the Interplay Between Sparsity and Training in Deep RL](https://arxiv.org/abs/2501.16729) | 이웃 칸만 잇는 구조가 끝까지 배우면 완전연결보다 낮음 | 본문 일부 |
| [Decentralized Control of Quadrotor Swarms with End-to-end Deep RL](https://arxiv.org/abs/2109.07735) | 이웃을 이어 붙인 MLP는 자주 부딪히고 DeepSets와 attention은 피함 | 본문 일부 |
| [Collision Avoidance and Navigation for a Quadrotor Swarm Using End-to-end Deep RL](https://arxiv.org/abs/2309.13285) | 장애물 목록을 몸 둘레 거리값으로 바꾸자 0.10→0.79, attention을 더하면 0.88 | 본문 일부 |
| [Dynamic Input for Deep RL in Autonomous Driving](https://arxiv.org/abs/1907.10994) | 차선 변경에서 DeepSets가 고정 칸 MLP보다 몇 % 나음 | 본문 일부 |
| [Social Attention for Autonomous Decision-Making in Dense Traffic](https://arxiv.org/abs/1911.12250) | 크기를 맞춘 비교에서 목록 MLP가 가장 나쁘고 attention이 가장 나음 | 본문 일부 |
| [Policy Architectures for Compositional Generalization in Control](https://arxiv.org/abs/2203.05960) | 물체가 하나면 비슷하고 둘 이상이면 DeepSets와 attention이 빠름 | 본문 일부 |
| [Exchangeable Input Representations for RL](https://arxiv.org/abs/2003.09022) | PPO. 늘어놓은 입력은 물체 2개를 넘으면 못 풀고 attention은 10개까지 | 본문 일부 |
| [Entity-based RL for Autonomous Cyber Defence](https://arxiv.org/abs/2410.17647) | 칸의 뜻이 고정이면 MLP도 물체 트랜스포머와 비슷 | 본문 일부 |
| [Collision Avoidance in Pedestrian-Rich Environments with Deep RL](https://arxiv.org/abs/1910.11689) | 정해진 칸과 LSTM의 성능이 비슷 | 본문 일부 |
| [구슬 나르기 PPO에서 MLP와 DeepSets 비교 (arXiv 2606.01332)](https://arxiv.org/abs/2606.01332) | 처음부터 물체 5개로 배우면 MLP와 DeepSets가 비슷 | 본문 일부 |
| [Relational Deep Reinforcement Learning](https://arxiv.org/abs/1806.01830) | 스타크래프트 미니게임 7개 중 5개에서 attention이 나음 | 본문 일부 |
| [AlphaStar](https://www.nature.com/articles/s41586-019-1724-z) | 유닛에 트랜스포머를 씀. 뺐을 때의 수치는 확인 못 함 | 요약·검색 |
| [Emergent Tool Use From Multi-Agent Autocurricula](https://arxiv.org/abs/1909.07528) | 숨바꼭질. 물체를 attention으로 봄 | 요약·검색 |
| [Mind the Phase](https://arxiv.org/abs/2609.06958) | 병렬 4,096개 PPO에서 학습률을 맞추면 SimBa와 MLP가 비슷 | 본문 일부 |
| [Stable Gradients for Stable Learning at Scale in Deep RL](https://arxiv.org/abs/2506.15544) | 기본 PPO는 망을 키우면 무너지고 잔차와 Kron 옵티마이저로 버팀 | 본문 일부 |
| [Scaling laws for single-agent RL](https://arxiv.org/abs/2301.13442) | 폭을 키우면 학습률을 그만큼 줄여야 함 | 본문 일부 |
| [No Representation, No Trust](https://arxiv.org/abs/2405.00662) | PPO도 특징이 무너지며 성적이 떨어질 수 있음 | 본문 일부 |
| [When Does Muon Help Agentic RL](https://arxiv.org/abs/2607.16169) | Muon의 RL 결과는 언어 모델뿐. 게임 PPO 근거는 찾지 못함 | 요약·검색 |
| [Pion](https://arxiv.org/abs/2605.19282) | 위와 함께 찾은 옵티마이저 자료 | 요약·검색 |
| [탄막 게임 강화학습 (IPSJ 240726)](https://ipsj.ixsq.nii.ac.jp/records/240726) | 화면 입력 탄막 피하기에서 학습법 비교 | 초록만 |
| [탄막 게임을 광선으로 감지한 DQN (2024)](https://doi.org/10.1145/3650215.3650381) | 입력 형태별 성적은 확인 못 함 | 요약·검색 |
| [총알 위치와 CNN을 쓴 학부 포스터 (2019)](https://docs.lib.purdue.edu/purc/2019/Posters/59) | 입력 형태별 성적은 확인 못 함 | 요약·검색 |
| [AlphaDefect: Expert-Level AI for Slay the Spire 2](https://arxiv.org/abs/2611.31076) | 무작위성이 큰 게임의 PPO. 학습률 절반과 묶음 두 배로 승률이 10~18%p 오름, 상태 연습의 효과는 뚜렷하지 않음 | 본문 일부 |
| [SpireNet: Search-Free RL across Six Characters in Slay the Spire 2](https://arxiv.org/abs/2612.14299) | 난도 분포를 바꿔 가다 마지막은 목표 난도에서만 배움. 이어받기가 처음부터보다 훨씬 나음 | 본문 일부 |
| [Multi-Agent Training for Pommerman](https://arxiv.org/abs/2407.00662) | 승률 55%에서 다음 상대로 올리면 성적이 크게 떨어졌다가 회복 | 본문 일부 |
| [SAPG: Split and Aggregate Policy Gradients](https://arxiv.org/abs/2407.20230) | 기준을 넘을 때마다 허용 오차를 10%씩 조임. PPO는 묶음을 키워도 어느 지점부터 나아지지 않음 | 본문 일부 |
| [Actor-Critic Pretraining for PPO](https://arxiv.org/abs/2602.23804) | 정책과 함께 가치망도 미리 맞추면 표본 효율이 나음 | 초록만 |
| [Self-Imitating PPO](https://arxiv.org/abs/2603.27515) | 성공한 궤적을 되풀이해 따라 하기 | 초록만 |
| [Trust Region Policy Optimization](https://arxiv.org/abs/1502.05477) | 한 상태에서 행동마다 같은 난수로 여러 번 이어서 돌려 보는 vine 추정 | 본문 일부 |
| [VinePPO](https://arxiv.org/abs/2410.01679) | 가치망 대신 이어서 돌려 본 결과의 평균으로 이득을 계산 | 본문 일부 |
| [RN-D: LayerNorm과 잔차 연결을 넣은 PPO 정책망](https://arxiv.org/abs/2601.23075) | 정책 기울기의 흔들림이 줄고, 폭 512는 256보다 낫지 않음 | 본문 일부 |
| [Critical states in RL](https://arxiv.org/abs/2008.11332) | 행동에 따라 결과가 크게 갈리는 상태를 찾아 따로 다룸 | 초록만 |

## 1대1 대전

격투 게임 논문은 게임 AI를 모은 앞의 표에도 있습니다.

| 자료 | 내용 | 읽은 정도 |
|---|---|---|
| [FootsiesGym: A Fighting Game Benchmark for Two-Player Zero-Sum Imperfect-Information Games](https://arxiv.org/abs/2607.06514) | 행동이 늦게 나가는 1대1 격투 게임의 셀프 플레이. 신경망 크기, 할인율, 엔트로피 설정을 참고함 | 본문 일부 |
| [Reevaluating Policy Gradient Methods for Imperfect-Information Games](https://arxiv.org/abs/2502.08938) | 숨은 정보가 있는 게임에서 잘 맞춘 PPO가 NFSP, PSRO보다 나음. 엔트로피 0.05~0.2가 가장 덜 뚫림 | 본문 일부 |
| [Can Go AIs be adversarially robust?](https://arxiv.org/abs/2406.12843) | 공격자를 넣고 다시 배우기를 9번 되풀이해도 새 공격자가 90% 이김 | 본문 일부 |
| [FightLadder](https://arxiv.org/abs/2406.02081) | 격투 게임의 경쟁 학습. 여러 학습법의 모델을 노린 상대가 88~97% 이김 | 본문 일부 |
| [TStarBot-X](https://arxiv.org/abs/2011.13729) | 지는 상대를 더 자주 만나는 대전 비율과 약점을 찾는 상대를 다시 만드는 규칙 | 본문 일부 |
| [At Human Speed: Deep RL with Action Delay](https://arxiv.org/abs/1810.07286) | 격투 게임에서 사람만큼 늦게 반응하는 학습 | 본문 일부 |
