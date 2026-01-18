# Phân tích kết quả và cải tiến

## 📊 Kết quả hiện tại (579 test cases)

### Metrics tổng quan:
- **Accuracy**: 16.6% (96/579) ⚠️
- **Exact Match**: 16.6%
- **F1 Score**: 0.352
- **Acc† (Model-based)**: 29.2%
- **Recall@3**: 50.8% (294/579)
- **Avg Latency**: 2.72s

## 🔍 Các vấn đề chính

### 1. Format Issues (Normalization)
**Vấn đề**: Nhiều cases có F1 > 0 nhưng Accuracy = 0 do format khác nhau
- "5 Ngày làm việc" vs "05 ngày làm việc" (F1=0.75, Acc=0)
- "7 Ngày làm việc" vs "07 ngày làm việc" (F1=0.75, Acc=0)
- "Ngày" vs "ngày" (case sensitivity)

**Giải pháp đã áp dụng**:
- ✅ Cải thiện `normalize_answer()` trong `evaluator.py`:
  - Normalize leading zeros: "05" → "5", "07" → "7"
  - Giữ nguyên số có dấu chấm/phẩy: "100.000" → "100.000"
- ✅ Cải thiện `_extract_final_answer()` trong `self_ask.py`:
  - Normalize số khi extract answer
  - Loại bỏ instruction text nếu có

### 2. LLM trả về câu dài thay vì ngắn gọn
**Vấn đề**: 
- Result 1: GT="Công nhận khu vực biển cấp tỉnh", Pred="Ngoài việc tiếp nhận, thẩm định và cấp giấy chứng nhận hoạt động nghiên cứu và phát triển công nghệ cao, cơ quan hành chính cấp tỉnh còn có trách nhiệm thực hiện thủ tục hành chính về việc công nhận khu vực biển"
- LLM lặp lại câu hỏi thay vì chỉ trả về câu trả lời

**Giải pháp đã áp dụng**:
- ✅ Thêm instruction vào prompt: "(Chỉ trả về câu trả lời ngắn gọn, không giải thích thêm)"
- ✅ Thêm instruction khi có intermediate answer: "(Lưu ý: Khi trả lời, chỉ cần đưa ra thông tin ngắn gọn từ tài liệu, không cần giải thích dài dòng)"
- ✅ Cải thiện `_extract_final_answer()` để loại bỏ instruction text

### 3. LLM nói "không có thông tin" khi có thông tin
**Vấn đề**:
- Result 2: GT="100.000 Đồng", Pred="Không có thông tin về phí công bố nội dung đăng ký"
- Intermediate answer bị cắt ở 1000 chars, mất phần quan trọng

**Giải pháp đã áp dụng**:
- ✅ Đã tăng intermediate_answer từ 500 → 1000 chars
- ⚠️ Có thể cần tăng thêm hoặc cải thiện cách cắt (cắt ở câu hoàn chỉnh)

### 4. Retrieval không tìm được đúng document
**Vấn đề**: Recall@3 = 50.8% - chỉ một nửa cases tìm được đúng doc

**Giải pháp đề xuất**:
- ⚠️ Tăng k từ 3 → 5 hoặc 10 để tăng recall
- ⚠️ Thử re-ranking với cross-encoder
- ⚠️ Cải thiện query formulation (có thể LLM tạo follow-up question không tốt)

## 🛠️ Các cải tiến đã thực hiện

### 1. Evaluator (`evaluator.py`)
- ✅ Cải thiện `normalize_answer()` để normalize leading zeros
- ✅ Giữ nguyên số có dấu chấm/phẩy (tiền tệ)

### 2. SelfAsk (`self_ask.py`)
- ✅ Thêm instruction vào prompt để LLM trả về ngắn gọn
- ✅ Cải thiện `_extract_final_answer()`:
  - Normalize leading zeros
  - Loại bỏ instruction text
  - Xử lý các edge cases tốt hơn

### 3. Prompt Engineering
- ✅ Thêm instruction khi yêu cầu final answer
- ✅ Thêm instruction khi có intermediate answer

## 📈 Kỳ vọng cải thiện

Sau các cải tiến này, kỳ vọng:
- **Accuracy**: Tăng từ 16.6% → ~25-30% (do normalize format issues)
- **F1 Score**: Tăng nhẹ do extract tốt hơn
- **Recall@3**: Giữ nguyên hoặc tăng nhẹ (nếu tăng k)

## 🔄 Các cải tiến tiếp theo (nếu cần)

1. **Tăng k trong retrieval**: Thử k=5 hoặc k=10
2. **Re-ranking**: Sử dụng cross-encoder để re-rank top-k results
3. **Query reformulation**: Cải thiện cách LLM tạo follow-up questions
4. **Better prompt**: Thêm examples về format ngắn gọn vào few-shot
5. **Answer extraction**: Sử dụng LLM để extract answer từ retrieved docs thay vì chỉ lấy doc đầu tiên
