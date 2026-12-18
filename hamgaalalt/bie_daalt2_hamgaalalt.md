# Бие даалт 2 – Машин сургалт (Titanic), LangChain агент, Q-Learning

## Файлын бүтэц
| Файл | Юу хийдэг |
|---|---|
| `bd2_1_titanic.py` | Titanic өгөгдөл дээр 3 ангилагч сургаж харьцуулах, шилдгийг `titanic_model.joblib`-д хадгалах |
| `bd2_2_agent.py` | LangChain агент: 3 хэрэгсэл (tool)-ээс зөвийг сонгож асуултад хариулна |
| `local_llm.py` | Локал LLM (Qwen2.5-1.5B-Instruct)-ийг LangChain-ий chat model болгох wrapper |
| `bd2_3_qlearning.py` | CartPole тоглоомд Q-Learning агент сургах |
| `titanic.csv` | 891 зорчигч, 12 багана |

---
## 1. `bd2_1_titanic.py` – Удирдлагатай сургалт (ангилал)
**Input:** `titanic.csv`. **Зорилт (y):** `Survived` (0/1).
**Алхмууд:**
1. EDA – хэмжээ, дутуу утга (`Age, Cabin, Embarked`), хүйс/зэрэглэлээр амьд үлдэлт.
2. **Feature engineering:** `FamilySize = SibSp + Parch + 1`, `IsAlone`.
3. Шинж: тоон `Age, Fare, FamilySize, IsAlone`; ангилал `Pclass, Sex, Embarked`.
4. `train_test_split(test_size=0.2, stratify=y)` – 80/20, ангийн харьцааг хадгална.
5. **`ColumnTransformer`** урьдчилсан боловсруулалт:
   - тоон: `SimpleImputer(median)` → `StandardScaler`
   - ангилал: `SimpleImputer(most_frequent)` → `OneHotEncoder`
6. 3 загвар: **Logistic Regression, Random Forest (300 мод, гүн 6), Gradient Boosting**.
7. **5-fold StratifiedKFold cross-validation** – дундаж accuracy-аар шилдгийг сонгоно.
8. Тест: accuracy, precision, recall, F1, classification report, confusion matrix.

**Output:** харьцуулах хүснэгт, `titanic_model.joblib`, `bd2_1_titanic.png` (3 график).

**Цээжлэх:**
- **Pipeline** – preprocessing + загварыг нэг объект болгоно → тестийн өгөгдлөөс мэдээлэл алдагдахгүй (data leakage үгүй).
- **Precision** = TP/(TP+FP) – "амьд" гэсэн таамгийн хэд нь зөв; **Recall** = TP/(TP+FN) – жинхэнэ амьд үлдсэнээс хэдийг олсон; **F1** – хоёрын гармоник дундаж.
- Cross-validation – нэг удаагийн хуваалтаас илүү найдвартай үнэлгээ.

---
## 2. `bd2_2_agent.py` + `local_llm.py` – LLM агент
**Агент** = LLM + хэрэгслүүд. LLM асуултыг уншаад аль хэрэгслийг ямар аргументаар дуудахаа шийднэ.

| Хэрэгсэл | Input | Output |
|---|---|---|
| `search_wikipedia(query)` | хайх үг | Wikipedia-ийн 2 хуудасны товч (API) |
| `titanic_statistics(group_by)` | `"Sex"/"Pclass"/"Embarked"` | бүлэг бүрийн амьд үлдэх хувь, тоо |
| `predict_survival(sex, age, pclass)` | хүйс, нас, зэрэглэл | сургасан загварын магадлал (≥ 0.5 → survives) |

- `@tool(description=...)` – LLM тайлбарыг уншиж хэрэгслийг сонгоно. `Literal[...]` – зөвшөөрөгдөх утгууд.
- `create_agent(LLM, tools, system_prompt)` – LangChain-ий ReAct агент.
- 4 тест асуулт, хүлээгдэж буй хэрэгсэлтэй харьцуулж **"Зөв хэрэгсэл сонгосон: x/4"** хэвлэнэ.
- `local_llm.py`: мессежүүдийг chat template болгож, загвар `<tool_call>{json}</tool_call>` гэж гаргасныг regex-ээр уншиж `tool_calls` болгоно. `do_sample=False` → тогтвортой хариу.

---
## 3. `bd2_3_qlearning.py` – Reinforcement Learning
**Орчин:** `CartPole-v1` (gymnasium) – тэргэн дээрх шонг унагахгүй барих. Үйлдэл: 2 (зүүн/баруун). Алхам бүр +1 шагнал, дээд 500.

- **Төлөв** тасралтгүй 4 тоо (тэрэгний байрлал, хурд, шонгийн өнцөг, өнцгийн хурд) → `np.digitize`-аар **хэсэгчилж** (discretize) Q-хүснэгтийн индекс болгоно. Q хэмжээ: 6×6×10×10×2.
- **ε-greedy:** ε магадлалаар санамсаргүй (судлах), бусад үед `argmax Q` (ашиглах). ε: 1.0 → ×0.999 → доод 0.02.
- **Q-шинэчлэл (ЦЭЭЖЛЭХ):**
  `Q[s][a] += α · (r + γ · max Q[s'] − Q[s][a])`, α = 0.1, γ = 0.99. Унасан (`terminated`) бол ирээдүйн утга 0.
- 6000 episode сургана, 500 тутамд сүүлийн 100-ийн дундажийг хэвлэнэ.

**Output:** санамсаргүй агент vs Q-learning агентын дундаж оноо (100 тоглолт), `bd2_3_qlearning.png` (сургалтын муруй).

**Асуулт:** α – сурах хурд; γ – ирээдүйн шагналыг хэр үнэлэх; ε – судлах/ашиглах тэнцвэр.
