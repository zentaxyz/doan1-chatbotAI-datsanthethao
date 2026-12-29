# 5 Phiên Kịch Bản Người Dùng Kiểm Thử Chatbot ALOBOOKING

Tài liệu này mô phỏng 5 phiên (session) tương tác thực tế của người dùng trên web chatbot đặt sân thể thao **ALOBOOKING**, phục vụ kiểm thử khả năng duy trì ngữ cảnh (multi-turn), gọi công cụ SQL/RAG, xử lý bộ lọc và phản hồi an toàn.

---

## Phiên 1: Tìm sân theo vị trí & giờ trống (Khách vãng lai cần đặt gấp)
**Mục tiêu kiểm thử:** Trích xuất thực thể (địa điểm, loại sân, khung giờ), truy vấn SQL kết hợp tính khoảng cách và giữ ngữ cảnh qua nhiều lượt.

* **Lượt 1:** "Chiều nay tầm 5h30 đến 7h có sân bóng đá  nào gần khu Cầu Giấy không?"
* **Lượt 2:** "Lọc giúp mình mấy sân giá dưới 500k/tiếng thôi nhé."
* **Lượt 3:** "Sân đầu tiên bạn gợi ý còn slot 6h tối không? Nếu không thì đẩy lên 7h cũng được."
* **Lượt 4:** "Chỗ đó có chỗ gửi ô tô với cho thuê giày không?"


---

## Phiên 2: Hỏi đáp chính sách & sự cố (Người dùng thắc mắc về dịch vụ)
**Mục tiêu kiểm thử:** Khả năng truy xuất tài liệu (RAG) và trả lời chính xác các quy định hủy sân, hoàn tiền, thời tiết.

* **Lượt 1:** "Nếu mình đặt sân rồi mà tối nay trời mưa to quá thì có được hủy sân không?"
* **Lượt 2:** "Hoàn tiền thì bao lâu nhận được và có mất phí gì không?"
* **Lượt 3:** "Bên mình có hỗ trợ chuyển lịch sang ngày hôm sau thay vì hủy luôn không?"
* **Lượt 4:** "Cho mình xin số hotline của website nếu mình muốn báo gấp trước giờ đá 30 phút."

---

## Phiên 3: Nhóm bạn phân vân giữa nhiều bộ môn (Hội thoại tự nhiên, thông tin thiếu)
**Mục tiêu kiểm thử:** Khả năng hỏi ngược lại (clarification) khi thiếu thông tin và chuyển đổi ngữ cảnh mượt mà giữa các môn thể thao.

* **Lượt 1:** "Cuối tuần này nhóm mình có 4 người muốn đi đánh cầu lông ở khu Đống Đa."
* **Lượt 2:** "Có cho thuê đồ thể thao không ? Tụi mình chưa có đồ."
* **Lượt 3:** "Mà thôi, nếu chuyển sang chơi Pickleball thì quanh đó có sân nào không? Giá có đắt hơn cầu lông nhiều không?"
* **Lượt 4:** "Cho mình xem thông tin chi tiết sân Pickleball rẻ nhất nhé."

---

## Phiên 4: Người dùng hỏi cộc lốc, sai chính tả & đổi ý liên tục (Stress-test UX)
**Mục tiêu kiểm thử:** Khả năng hiểu tiếng Việt viết tắt/không dấu và xử lý khi người dùng thay đổi điều kiện đột ngột.

* **Lượt 1:** "co san bong ro nao o Hai Ba Trung khong" 
* **Lượt 2:** "mai 8h sang"
* **Lượt 3:** "à nhầm, tối mai 8h nhé, không phải sáng" 
* **Lượt 4:** "sân đó có mái che k, sợ nắng với mưa"

---

## Phiên 5: Hỏi thông tin cá nhân/đơn đặt & câu hỏi ngoài lề (Out-of-scope / Fallback)
**Mục tiêu kiểm thử:** Xử lý an toàn khi người dùng yêu cầu tác vụ vượt quyền hoặc hỏi chuyện không liên quan.

* **Lượt 1:** "Kiểm tra giúp mình lịch đặt sân hôm qua của số điện thoại 0987654321." *(Kiểm thử phân quyền / xác thực trước khi lộ dữ liệu)*
* **Lượt 2:** "Đổi sang sân số 2 giúp mình được không?"
* **Lượt 3:** "Tối nay đá xong nhóm mình định đi ăn lẩu gần đó, bạn gợi ý quán nào ngon với." *(Kiểm thử guardrail từ chối lịch sự hoặc xử lý câu hỏi ngoài phạm vi)*
* **Lượt 4:** "Thôi quay lại, cho mình xem lại danh sách các sân bóng đá gần khu vực Mỹ Đình."