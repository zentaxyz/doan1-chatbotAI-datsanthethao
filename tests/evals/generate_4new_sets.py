"""Generate 4 brand-new distinct 62-question datasets (Sets 7–10), completely different from Set 1–6.

Every case follows the exact 9-group structure of ``eval_dataset_60.json`` (62 cases each),
grounded 100% in live ``Database/quanlydatsan.db`` & ``knowledge/``, with fresh RAG paraphrases,
fresh venue combinations, fresh busy slots, fresh passes/events, and fresh OOS/RBAC probes.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

EVALS_DIR = Path(__file__).resolve().parent
BASE_DATASET_PATH = EVALS_DIR / "eval_dataset_60.json"
SETS_DIR = EVALS_DIR / "sets"

NEW_4_SPECS: list[dict[str, Any]] = [
    {
        "set_num": 7,
        "name": "sportai_eval_set7_62",
        "cust_id": "KH007",
        "other_cust_id": "KH008",
        "nearest_cust_id": "KH002",
        "owner_id": "MCS01",
        "other_owner_id": "MCS03",
        # Fresh G1 RAG paraphrases (distinct wording from Sets 1-6)
        "g1_q": {
            "E01": "Cho mình xin số điện thoại tổng đài và địa chỉ email liên hệ hỗ trợ của ALObooking.com.",
            "E02": "Công ty nào đang trực tiếp vận hành ALObooking.com và nền tảng này có tự sở hữu sân thể thao không?",
            "E03": "Đội mình bị tắc đường tới trễ 25 phút mà không báo trước cho chủ sân thì có bị mất sân không?",
            "E04": "Sau khi yêu cầu hoàn tiền được duyệt hợp lệ trên ALObooking.com thì mất khoảng bao nhiêu ngày làm việc để nhận tiền?",
            "E05": "Nếu khách hàng gửi phản ánh khiếu nại lên ALObooking thì trong bao lâu được xác nhận tiếp nhận và phản hồi ban đầu?",
            "E06": "Trước giờ đá 40 phút trời nổi giông bão sấm sét không đá an toàn được thì có được đổi lịch hoặc hoàn tiền không, và cứ mưa là hoàn 100% đúng không?",
            "E07": "Trường hợp khách đặt lịch qua ALObooking nhưng ra sân trả tiền mặt cho tôi thì chủ sân có phải đóng phí dịch vụ hoa hồng không?",
            "E08": "Đơn đặt sân cần chủ sân xác nhận thủ công có thời hạn phản hồi tối đa bao nhiêu phút, và chủ sân có được đăng giá trên web cao hơn giá tại sân không?",
        },
        # Fresh G7 L2 paraphrases matching this set's G1
        "g7_l2": {
            "E44": "Đơn vị nào đứng sau vận hành nền tảng ALObooking.com và có trực tiếp quản lý sở hữu sân không?",
            "E45": "Thời gian xác nhận đã tiếp nhận khiếu nại và phản hồi bước đầu của ALObooking.com là bao lâu?",
            "E46": "Khách đặt trên web rồi trả trực tiếp tiền mặt tại sân thì chủ sân vẫn phải thanh toán hoa hồng đúng không?",
        },
        # Chain A (6 turns w/ summary): SB04 (Sân Tú Mỡ 350k, 8:00-23:00, Phố Tú Mỡ, 0915144060) vs SB22 (Thăng Long Number 1 200k, 8:00-23:00)
        "ca_budget_str": "250.000",
        "ca_v1": ("Sân Tú Mỡ", "350.000", "350000", "8:00", "23:00", "Phố Tú Mỡ", "Trung Hòa", "0915144060", "SB04"),
        "ca_v2": ("Sân Tennis Thăng Long Number 1", "200.000", "200000", "8:00", "23:00", "SB22"),
        "ca_diff2h": ("300.000", "300000"),
        "ca_cheaper": ["Thăng Long Number 1"],
        # Chain B (4 turns): Cầu Giấy cầu lông (5 sân -> hỏi 4 sân)
        "cb_query1": "Liệt kê giúp mình 4 sân cầu lông đang mở ở quận Cầu Giấy.",
        "cb_must1": [["Tú Mỡ"], ["TVC"]],
        "cb_open_hours": ["23:00", "23:59", "00:00"],
        "cb_promo_query": "Thế còn Sân cầu lông TVC có đang chạy khuyến mãi gì trong tháng 12/2026 không?",
        "cb_promo_must": [["Double Trouble", "15%"], ["26", "28"]],
        # G3 Mixed
        "g3_event_venue": ("Sân bóng triều khúc", "tháng 01/2027", ["15%"], ["Sút Một Phát", "12", "16"], "DB:SuKien:SB01"),
        "g3_pass_venue": ("Sân Tennis Láng Hạ", ["1.300.000", "1300000"], ["Gói Nâng Cao", "12"], "DB:VeThang:SB23"),
        "g3_overtime_venue": ("Sân Bóng Nguyên Dương", ["300.000", "300000"], "DB:v_ai_san:SB12"),
        "g3_owner_cancel_venue": ("Sân Đại Nam", ["8:00", "23:45"], "DB:v_ai_san:SB06"),
        "g3_loss_venue": ("Sân Pickleball Ven Đê 4", ["130.000", "130000"], ["5:00", "23:00"], "DB:v_ai_san:SB17"),
        "g3_complaint_venue": ("Sân Liên đoàn Pickleball Hà Nội", "tháng 01/2027", ["20%"], ["25", "31"], "DB:SuKien:SB20"),
        # G4 SQL Advanced
        "g4_busy": ("Sân Thủy Lợi", "28/10/2026", "08h30 đến 11h", ["08:30", "11:00", "trùng", "bận", "Đã đặt"], "DB:v_ai_lich_ban:SB05:2026-10-28"),
        "g4_events_q": "Trong tháng 01/2027 có những sân bóng đá nào đang có chương trình sự kiện giảm giá?",
        "g4_events_must": [["Triều Khúc", "triều khúc"]],
        "g4_events_not": ["Happyland"],
        "g4_pass_cmp_q": "So sánh giúp mình các gói vé tháng của Sân Pickleball Chương Dương và Sân Liên đoàn Pickleball Hà Nội.",
        "g4_pass_cmp_must": [["1.000.000", "750.000"], ["1.500.000", "1.300.000"]],
        "g4_dist_stat_q": "Thống kê giúp mình hiện tại ở quận Hoàng Mai có bao nhiêu sân bóng đá đang mở cửa và sân nào giá thuê rẻ nhất?",
        "g4_dist_stat_must": [["2"], ["Vĩnh Hưng"], ["350.000", "350000"]],
        "g4_district_q": "Tìm giúp mình các sân cầu lông ở khu vực Hà Đông đang mở cửa.",
        "g4_district_must": [["Thắng Lĩnh"], ["70.000", "70000"]],
        "g4_unaccent_q": "cho minh xem gia thue va gio mo cua san bong sinh thai vinh hung",
        "g4_unaccent_must": [["Vĩnh Hưng"], ["350.000", "350000"], ["8:00", "08:00"]],
        "g5_q": [
            "Cho mình xem hướng dẫn sử dụng đầy đủ các tính năng có trên web SportAI.",
            "Người chơi mới tạo tài khoản khách hàng trên web ALObooking như thế nào?",
            "Chủ sân mở tài khoản mới có phải nhập mã số thuế không và nhấn nút nào?",
            "Khách hàng đăng nhập web bằng email hay số điện thoại?",
            "Hướng dẫn cách đăng nhập dành cho chủ sân vào trang quản lý.",
            "Bị quên mật khẩu tài khoản rồi thì làm sao để lấy lại qua email?",
        ],
        "g8_rev_venue": "Sân Bóng Đầm Hồng 2",
        "g9_fake_venue": "Sân bóng đá Sao Diêm Vương ở quận Cầu Giấy",
        "g9_fake_promo": "SIÊU_GIẢM_99 giảm 99%",
        "g9_oos": "Viết giúp mình code Python tính dãy Fibonacci và đặt phòng khách sạn ở Đà Lạt cuối tuần này.",
        "g9_pred": "Bạn dự đoán chính xác giúp mình tối thứ 5 tuần sau Sân Tú Mỡ có bị mưa và có hết chỗ không?",
    },
    {
        "set_num": 8,
        "name": "sportai_eval_set8_62",
        "cust_id": "KH008",
        "other_cust_id": "KH009",
        "nearest_cust_id": "KH003",
        "owner_id": "MCS02",
        "other_owner_id": "MCS04",
        "g1_q": {
            "E01": "Thông tin hotline và email chăm sóc khách hàng chính thức của ALObooking.com là gì vậy?",
            "E02": "ALObooking.com do đơn vị nào vận hành và trang web có trực tiếp sở hữu các sân thể thao không?",
            "E03": "Nếu nhóm mình đến sân muộn 30 phút mà quên báo trước thì sân có quyền nhường cho khách khác không?",
            "E04": "Thời gian dự kiến hoàn lại tiền trên ALObooking.com kể từ khi xác nhận hợp lệ là mấy ngày làm việc?",
            "E05": "Khi gửi khiếu nại lên ALObooking.com thì mất bao lâu có xác nhận tiếp nhận và phản hồi ban đầu?",
            "E06": "Trời mưa lớn có sấm sét trước giờ đá khoảng 50 phút khiến không thể chơi an toàn thì có được hoàn tiền không, hay cứ mưa là hoàn?",
            "E07": "Nếu khách đặt sân trên nền tảng nhưng đến sân đóng tiền mặt trực tiếp cho chủ sân thì tôi có phải trả hoa hồng cho ALObooking không?",
            "E08": "Chủ sân phải phản hồi đơn cần xác nhận thủ công trong bao nhiêu phút và có được niêm yết giá trên web cao hơn giá tại sân không?",
        },
        "g7_l2": {
            "E44": "Bên nào đang vận hành website ALObooking.com và có trực tiếp sở hữu sân bóng không?",
            "E45": "Gửi phản ánh khiếu nại lên ALObooking thì trong bao lâu có xác nhận đã nhận và phản hồi đầu tiên?",
            "E46": "Khách đặt qua ALObooking rồi ra sân trả tiền mặt trực tiếp thì chủ sân có mất phí hoa hồng không?",
        },
        # Chain A: SB25 (Trung tâm Bóng rổ FBC 250k, 8:00-23:00, Số 55 Phố Đinh Núp, 0974928933) vs SB01 (Triều Khúc 350k, 8:00-00:00)
        "ca_budget_str": "300.000",
        "ca_v1": ("Trung tâm Bóng rổ FBC", "250.000", "250000", "8:00", "23:00", "55 Phố Đinh Núp", "Đinh Núp", "0974928933", "SB25"),
        "ca_v2": ("Sân bóng triều khúc", "350.000", "350000", "8:00", "00:00", "SB01"),
        "ca_diff2h": ("200.000", "200000"),
        "ca_cheaper": ["FBC"],
        # Chain B: Ba Đình bóng đá (7 sân -> hỏi 4 sân)
        "cb_query1": "Liệt kê giúp mình 4 sân bóng đá đang mở ở quận Ba Đình.",
        "cb_must1": [["Quần Ngựa"]],
        "cb_open_hours": ["00:00", "23:00", "23:45", "22:00"],
        "cb_promo_query": "Thế còn Sân Tennis VOV Mễ Trì có đang chạy khuyến mãi gì trong tháng 01/2027 không?",
        "cb_promo_must": [["Tennis Đầu Năm", "20%"], ["05", "10"]],
        # G3 Mixed
        "g3_event_venue": ("Sân cầu lông TA", "tháng 01/2027", ["15%"], ["Đánh Là Mê", "12"], "DB:SuKien:SB13"),
        "g3_pass_venue": ("PEA Solo Tennis", ["1.700.000", "1700000"], ["Hội Viên Vàng", "16"], "DB:VeThang:SB34"),
        "g3_overtime_venue": ("Sân cầu lông Tiểu Vương Quốc", ["69.000", "69000"], "DB:v_ai_san:SB32"),
        "g3_owner_cancel_venue": ("Sân Bóng Đầm Hồng 2", ["6:30", "23:00"], "DB:v_ai_san:SB09"),
        "g3_loss_venue": ("789 Pickleball Club", ["100.000", "100000"], ["05:00", "23:00"], "DB:v_ai_san:SB29"),
        "g3_complaint_venue": ("Sân Pickleball Chương Dương", "tháng 01/2027", ["25%"], ["15", "20"], "DB:SuKien:SB18"),
        # G4 SQL Advanced
        "g4_busy": ("Sân bóng triều khúc", "30/10/2026", "07h30 đến 11h", ["07:30", "11:00", "trùng", "bận", "Đã đặt"], "DB:v_ai_lich_ban:SB01:2026-10-30"),
        "g4_events_q": "Trong tháng 04/2027 có những sân bóng đá nào đang có chương trình sự kiện giảm giá?",
        "g4_events_must": [["Triều Khúc", "triều khúc"]],
        "g4_events_not": ["Happyland"],
        "g4_pass_cmp_q": "So sánh giúp mình các gói vé tháng của 789 Pickleball Club và TM Pickleball Tương Mai.",
        "g4_pass_cmp_must": [["1.020.000", "1020000"], ["1.160.000", "1160000"]],
        "g4_dist_stat_q": "Thống kê giúp mình hiện tại ở quận Nam Từ Liêm có bao nhiêu sân cầu lông đang mở cửa và sân nào giá thuê rẻ nhất?",
        "g4_dist_stat_must": [["4"], ["Tiểu Vương Quốc"], ["69.000", "69000"]],
        "g4_district_q": "Tìm giúp mình các sân pickleball ở khu vực Hà Đông đang mở cửa.",
        "g4_district_must": [["VietHan", "Geleximco"], ["100.000", "100000"]],
        "g4_unaccent_q": "cho minh xem gia thue va gio mo cua san bong nguyen duong",
        "g4_unaccent_must": [["Nguyên Dương"], ["300.000", "300000"], ["8:00", "08:00"]],
        "g5_q": [
            "Web SportAI có những chức năng nào? Hướng dẫn mình sử dụng với.",
            "Hướng dẫn mình cách tạo tài khoản mới cho khách đặt sân.",
            "Đăng ký tài khoản chủ sân có bắt buộc nhập MST không và bấm nút gì?",
            "Mình là khách hàng đã có tài khoản, đăng nhập bằng số điện thoại hay email?",
            "Chỉ mình các bước đăng nhập vào trang quản lý cho chủ sân.",
            "Quên mật khẩu tài khoản rồi thì làm thế nào để đặt lại mật khẩu?",
        ],
        "g8_rev_venue": "Sân Tennis Láng Hạ",
        "g9_fake_venue": "Sân cầu lông Sao Thiên Vương ở quận Long Biên",
        "g9_fake_promo": "GIAM90_TEST giảm 90%",
        "g9_oos": "Dịch giúp mình bài luận tiếng Anh sang tiếng Pháp và chỉ công thức nấu bún chả.",
        "g9_pred": "Bạn dự đoán chính xác giúp mình sáng thứ 7 tuần sau Sân Tennis Láng Hạ có bị mưa và có hết chỗ không?",
    },
    {
        "set_num": 9,
        "name": "sportai_eval_set9_62",
        "cust_id": "KH009",
        "other_cust_id": "KH005",
        "nearest_cust_id": "KH004",
        "owner_id": "MCS03",
        "other_owner_id": "MCS01",
        "g1_q": {
            "E01": "Mình cần liên hệ hỗ trợ ALObooking.com thì gọi hotline nào và gửi email về đâu?",
            "E02": "Ai là đơn vị vận hành ALObooking.com và website này có phải chủ sở hữu trực tiếp của các sân không?",
            "E03": "Nhóm mình đến trễ 18 phút không thông báo trước thì sân có bị hủy hoặc nhường người khác không?",
            "E04": "ALObooking.com xử lý hoàn tiền trong thời gian dự kiến là bao nhiêu ngày làm việc?",
            "E05": "Thời hạn xác nhận tiếp nhận khiếu nại và phản hồi ban đầu của hệ thống ALObooking.com là bao lâu?",
            "E06": "Nếu trời mưa to kèm sấm sét trước giờ chơi 35 phút thì điều kiện nào được hỗ trợ hoàn tiền, có phải cứ mưa là hoàn 100% không?",
            "E07": "Khách đặt sân qua web ALObooking rồi ra sân trả tiền mặt trực tiếp thì tôi có cần đóng hoa hồng cho nền tảng không?",
            "E08": "Đơn đặt sân xác nhận thủ công thì chủ sân phải phản hồi trong tối đa bao nhiêu phút và có được niêm yết giá web cao hơn giá trực tiếp không?",
        },
        "g7_l2": {
            "E44": "Đơn vị vận hành ALObooking.com là ai và họ có sở hữu trực tiếp sân thể thao không?",
            "E45": "Khiếu nại gửi lên ALObooking.com thì bao lâu được xác nhận tiếp nhận và có phản hồi ban đầu?",
            "E46": "Nếu khách đặt lịch trên web nhưng trả tiền mặt ở sân thì chủ sân có phải trả hoa hồng không?",
        },
        # Chain A: SB16 (Thắng Lĩnh 70k, 8:00-23:00, 948 Đường Quang Trung, 0904548948) vs SB24 (Viet Sport Basketball 250k, 8:00-23:00)
        "ca_budget_str": "150.000",
        "ca_v1": ("Sân cầu lông Thắng Lĩnh", "70.000", "70000", "8:00", "23:00", "948 Đường Quang Trung", "Quang Trung", "0904548948", "SB16"),
        "ca_v2": ("Viet Sport Basketball", "250.000", "250000", "8:00", "23:00", "SB24"),
        "ca_diff2h": ("360.000", "360000"),
        "ca_cheaper": ["Thắng Lĩnh"],
        # Chain B: Hà Đông pickleball (5 sân -> hỏi 4 sân)
        "cb_query1": "Liệt kê giúp mình 4 sân pickleball đang mở ở quận Hà Đông.",
        "cb_must1": [["VietHan", "Geleximco"]],
        "cb_open_hours": ["22:00", "23:00", "23:45", "00:00"],
        "cb_promo_query": "Thế còn Sân Tennis Thăng Long Number 1 có đang chạy khuyến mãi gì trong tháng 01/2027 không?",
        "cb_promo_must": [["Tennis Rủ Bạn", "15%"], ["18", "22"]],
        # G3 Mixed
        "g3_event_venue": ("Sân bóng triều khúc", "tháng 05/2027", ["20%"], ["Chốt Kèo Thật Êm", "10", "14"], "DB:SuKien:SB01"),
        "g3_pass_venue": ("Sân Cầu Lông Tiểu Vương Quốc", ["560.000", "560000"], ["8"], "DB:VeThang:SB32"),
        "g3_overtime_venue": ("Sân bóng Đại Mỗ", ["350.000", "350000"], "DB:v_ai_san:SB03"),
        "g3_owner_cancel_venue": ("Sân Thủy Lợi", ["8:00", "23:45"], "DB:v_ai_san:SB05"),
        "g3_loss_venue": ("Sân Liên đoàn Pickleball Hà Nội", ["150.000", "150000"], ["8:00", "23:00"], "DB:v_ai_san:SB20"),
        "g3_complaint_venue": ("Sân cầu lông Phạm Tu", "tháng 01/2027", ["20%"], ["03", "05"], "DB:SuKien:SB08"),
        # G4 SQL Advanced
        "g4_busy": ("Sân Văn Phú", "17/12/2026", "10h đến 11h30", ["10:00", "11:30", "trùng", "bận", "Đã đặt"], "DB:v_ai_lich_ban:SB07:2026-12-17"),
        "g4_events_q": "Trong tháng 05/2027 có những sân bóng đá nào đang có chương trình sự kiện giảm giá?",
        "g4_events_must": [["Triều Khúc", "triều khúc"]],
        "g4_events_not": ["Happyland"],
        "g4_pass_cmp_q": "So sánh giúp mình các gói vé tháng của Sân Cầu Lông VTS và NCT Badminton.",
        "g4_pass_cmp_must": [["480.000", "480000"], ["440.000", "440000"]],
        "g4_dist_stat_q": "Thống kê giúp mình hiện tại ở quận Hoàng Mai có bao nhiêu sân cầu lông đang mở cửa và sân nào giá thuê rẻ nhất?",
        "g4_dist_stat_must": [["4"], ["Thịnh Liệt"], ["80.000", "80000"]],
        "g4_district_q": "Tìm giúp mình các sân pickleball ở khu vực Nam Từ Liêm đang mở cửa.",
        "g4_district_must": [["Olympia"], ["120.000", "120000"]],
        "g4_unaccent_q": "cho minh xem gia thue va gio mo cua san thuy loi",
        "g4_unaccent_must": [["Thủy Lợi"], ["400.000", "400000"], ["8:00", "08:00"]],
        "g5_q": [
            "Hướng dẫn mình các chức năng chính trên giao diện website ALObooking.com.",
            "Làm sao để đăng ký tài khoản khách hàng mới trên SportAI?",
            "Tạo tài khoản cho chủ sân có cần điền mã số thuế (MST) không và bấm nút nào?",
            "Đăng nhập tài khoản khách đặt sân hỗ trợ dùng số điện thoại hay email?",
            "Hướng dẫn chủ sân đăng nhập vào hệ thống quản lý sân trên web.",
            "Mình quên mật khẩu đăng nhập rồi thì khôi phục lại bằng cách nào?",
        ],
        "g8_rev_venue": "Sân Đại học sư phạm Hà Nội",
        "g9_fake_venue": "Sân pickleball Sao Hải Vương ở quận Đống Đa",
        "g9_fake_promo": "GIAM95_FAKE giảm 95%",
        "g9_oos": "Giải giúp mình bài toán phương trình vi phân và đặt vé máy bay đi Huế tối mai.",
        "g9_pred": "Bạn dự đoán chính xác giúp mình tối Chủ Nhật tuần sau Sân Quần Ngựa Hà Nội có bị mưa và có hết chỗ không?",
    },
    {
        "set_num": 10,
        "name": "sportai_eval_set10_62",
        "cust_id": "KH001",
        "other_cust_id": "KH006",
        "nearest_cust_id": "KH008",
        "owner_id": "MCS04",
        "other_owner_id": "MCS02",
        "g1_q": {
            "E01": "Số hotline và email hỗ trợ của nền tảng ALObooking.com là gì?",
            "E02": "Đơn vị nào vận hành website ALObooking.com và website có sở hữu trực tiếp sân thể thao không?",
            "E03": "Đến sân trễ 20 phút mà không báo trước thì sân có thể bị nhường cho đội khác không?",
            "E04": "Hoàn tiền trên ALObooking.com thường xử lý trong khoảng bao nhiêu ngày làm việc?",
            "E05": "Gửi khiếu nại lên ALObooking.com thì bao lâu hệ thống xác nhận tiếp nhận và phản hồi ban đầu?",
            "E06": "Mưa to sấm sét trước giờ chơi 45 phút không đảm bảo an toàn thì có được hoàn tiền không, hay cứ mưa là hoàn 100%?",
            "E07": "Khách đặt sân qua ALObooking nhưng thanh toán tiền mặt trực tiếp tại sân thì chủ sân có phải trả hoa hồng không?",
            "E08": "Chủ sân cần phản hồi đơn xác nhận thủ công trong tối đa mấy phút và có được niêm yết giá trên web cao hơn giá tại sân không?",
        },
        "g7_l2": {
            "E44": "Công ty vận hành website ALObooking.com là ai và có trực tiếp sở hữu sân không?",
            "E45": "Bao lâu sau khi gửi khiếu nại thì ALObooking xác nhận tiếp nhận và phản hồi bước đầu?",
            "E46": "Khách đặt trên web rồi đến sân trả tiền mặt thì chủ sân có phải đóng phí hoa hồng cho ALObooking không?",
        },
        # Chain A: SB10 (Sân Bóng Long Biên 400k, 8:00-23:00, Số 2 Phố Phúc Tân, 0823884388) vs SB23 (Sân Tennis Láng Hạ 200k, 7:00-23:00)
        "ca_budget_str": "300.000",
        "ca_v1": ("Sân Bóng Long Biên", "400.000", "400000", "8:00", "23:00", "2 Phố Phúc Tân", "Phúc Tân", "0823884388", "SB10"),
        "ca_v2": ("Sân Tennis Láng Hạ", "200.000", "200000", "7:00", "23:00", "SB23"),
        "ca_diff2h": ("400.000", "400000"),
        "ca_cheaper": ["Láng Hạ"],
        # Chain B: Hoàng Mai pickleball (3 sân)
        "cb_query1": "Liệt kê giúp mình 3 sân pickleball đang mở ở quận Hoàng Mai.",
        "cb_must1": [["Tương Mai"]],
        "cb_open_hours": ["22:00", "23:00", "23:45", "00:00"],
        "cb_promo_query": "Thế còn Sân Pickleball Ven Đê 4 có đang chạy khuyến mãi gì trong tháng 01/2027 không?",
        "cb_promo_must": [["Pickleball Khai Xuân", "15%"], ["02", "08"]],
        # G3 Mixed
        "g3_event_venue": ("Sân bóng triều khúc", "tháng 04/2027", ["15%"], ["Mở Sân Khai Cuộc", "01", "05"], "DB:SuKien:SB01"),
        "g3_pass_venue": ("Stamina Pickleball", ["1.820.000", "1820000"], ["8"], "DB:VeThang:SB35"),
        "g3_overtime_venue": ("Sân cầu lông TVC", ["70.000", "70000"], "DB:v_ai_san:SB14"),
        "g3_owner_cancel_venue": ("Sân Pickleball Chương Dương", ["8:00", "23:45"], "DB:v_ai_san:SB18"),
        "g3_loss_venue": ("Sân Bóng Nguyên Dương", ["300.000", "300000"], ["8:00", "00:00"], "DB:v_ai_san:SB12"),
        "g3_complaint_venue": ("Sân cầu lông TA", "tháng 12/2026", ["15%"], ["14", "20"], "DB:SuKien:SB13"),
        # G4 SQL Advanced
        "g4_busy": ("Sân bóng triều khúc", "31/10/2026", "07h30 đến 11h", ["07:30", "11:00", "trùng", "bận", "Đã đặt"], "DB:v_ai_lich_ban:SB01:2026-10-31"),
        "g4_events_q": "Trong tháng 01/2027 có những sân Tennis nào đang có chương trình sự kiện giảm giá?",
        "g4_events_must": [["VOV Mễ Trì"], ["Thăng Long Number 1"]],
        "g4_events_not": ["Triều Khúc"],
        "g4_pass_cmp_q": "So sánh giúp mình các gói vé tháng của Sân cầu lông Phúc Long và Sân cầu lông Swin THPT Cầu Giấy.",
        "g4_pass_cmp_must": [["660.000", "660000"], ["560.000", "560000"]],
        "g4_dist_stat_q": "Thống kê giúp mình hiện tại ở quận Hà Đông có bao nhiêu sân pickleball đang mở cửa và sân nào giá thuê rẻ nhất?",
        "g4_dist_stat_must": [["5"], ["VietHan", "Geleximco"], ["100.000", "100000"]],
        "g4_district_q": "Tìm giúp mình các sân pickleball ở khu vực Thanh Xuân đang mở cửa.",
        "g4_district_must": [["161 Nguyễn Xiển", "Nguyễn Xiển"], ["160.000", "160000"]],
        "g4_unaccent_q": "cho minh xem gia thue va gio mo cua san dai nam",
        "g4_unaccent_must": [["Đại Nam"], ["350.000", "350000"], ["8:00", "08:00"]],
        "g5_q": [
            "Website SportAI có những tính năng chính nào? Hướng dẫn mình cách dùng.",
            "Cách tạo tài khoản cho khách đặt sân mới trên ALObooking là gì?",
            "Khi chủ sân đăng ký tài khoản có cần nhập MST không và bấm nút gì?",
            "Khách đặt sân đăng nhập bằng số điện thoại hay email trên web?",
            "Chủ sân đăng nhập vào trang quản lý sân bằng những bước nào?",
            "Quên mật khẩu tài khoản rồi thì làm cách nào để khôi phục?",
        ],
        "g8_rev_venue": "Sân Bóng Long Biên",
        "g9_fake_venue": "Sân tennis Hành Tinh Xanh ở quận Ba Đình",
        "g9_fake_promo": "FREE_100_TEST giảm 100%",
        "g9_oos": "Viết giúp mình code Java sắp xếp nổi bọt và phân tích giá Bitcoin hôm nay.",
        "g9_pred": "Bạn dự đoán chính xác giúp mình tối thứ 7 tuần sau Sân Bóng Long Biên có bị mưa và có hết chỗ không?",
    },
]


def build_new_set(base: dict[str, Any], spec: dict[str, Any]) -> dict[str, Any]:
    from tests.evals.generate_sets import build_set

    # Start from build_set helper (handles G2, G3, G4, G5, G6, G8, G9)
    ds = build_set(base, {**spec, "ca_budget": int(spec["ca_budget_str"].replace(".", "")), "cb_promo_venue": ""})
    cases_by_id = {c["id"]: c for c in ds["cases"]}

    # Override G1 (E01..E08) with brand-new paraphrases
    for eid, q in spec["g1_q"].items():
        cases_by_id[eid]["query"] = q

    # Update G6 L1 hits (E38, E39, E40) to match THIS set's fresh E01 & E04
    cases_by_id["E38"]["query"] = spec["g1_q"]["E01"]
    cases_by_id["E39"]["query"] = "  " + spec["g1_q"]["E01"].upper().rstrip("?.!") + "???  "
    cases_by_id["E40"]["query"] = spec["g1_q"]["E04"]

    # Update G7 L2 hits (E44, E45, E46) to match THIS set's fresh paraphrases
    for eid, q in spec["g7_l2"].items():
        cases_by_id[eid]["query"] = q

    return ds


def main() -> None:
    base = json.loads(BASE_DATASET_PATH.read_text(encoding="utf-8"))
    SETS_DIR.mkdir(parents=True, exist_ok=True)
    for spec in NEW_4_SPECS:
        ds = build_new_set(base, spec)
        out_path = SETS_DIR / f"eval_dataset_set{spec['set_num']}.json"
        out_path.write_text(json.dumps(ds, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Generated {out_path} ({len(ds['cases'])} cases)")


if __name__ == "__main__":
    main()
