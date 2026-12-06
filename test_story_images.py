import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch,Mock
import story_images as im

def hit(i,tags='football, soccer',kind='illustration'):
 return {'id':i,'type':kind,'tags':tags,'webformatURL':f'https://cdn.pixabay.com/photo/{i}.jpg','pageURL':f'https://pixabay.com/illustrations/{i}/'}

class Images(unittest.TestCase):
 def setUp(self):
  im._queries.clear();im._metadata.clear()
 def test_story_beats_generic_setting_and_ignores_names(self):
  keys,scores=im.subjects('Zayn scored in the football match. Football was his favourite sport.','The football match','A general adventure setting',['Friendship'])
  self.assertEqual(keys[0],'football');self.assertNotIn('zayn',' '.join(keys))
 def test_unrelated_setting_not_in_story_excluded(self):
  keys,_=im.subjects('A rocket carried an astronaut into space.','Space mission','A forest',['pirate'])
  self.assertEqual(keys[0],'space');self.assertNotIn('forest',keys);self.assertNotIn('pirate',keys)
 def test_no_visual_terms_no_request(self):
  with patch.object(im,'_api') as api:
   self.assertIsNone(im.find_illustration('key',story='Amira helped Sam feel confident.')['image_url']);api.assert_not_called()
 def test_legacy_setting_supported(self):
  self.assertEqual(im.subjects(setting='A magical forest')[0],['forest'])
 def test_exact_words_no_substring(self):
  self.assertNotIn('cat',im.subjects(story='A complicated education project.')[0])
 def test_relevance_and_safe_types(self):
  keys,scores=im.subjects('The football team played football.','Football')
  candidates=im.rank([hit(1,'castle, fantasy'),hit(2),hit(3,kind='photo'),{**hit(4),'webformatURL':'https://evil.example/x'}],keys,scores,[])
  self.assertEqual([x[2]['id'] for x in candidates],[2])
 def test_do_not_repeat_if_fresh_suitable_result_exists(self):
  keys,scores=im.subjects('Football soccer.','Football')
  self.assertEqual([x[2]['id'] for x in im.rank([hit(1),hit(2)],keys,scores,['1'])],[2])
 def test_one_result_can_repeat_instead_of_becoming_irrelevant(self):
  keys,scores=im.subjects('Football.','Football')
  self.assertEqual(im.rank([hit(1),hit(2,'castle')],keys,scores,['1'])[0][2]['id'],1)
 def test_search_fallback_keeps_actual_subject_no_fantasy(self):
  with patch.object(im,'_search',side_effect=[[],[hit(4,'space, rocket')]]) as search,patch.object(im,'_download'):
   result=im.find_illustration('key',story='A rocket flies into space.',title='',setting='')
  self.assertEqual(result['image_url'],'/story-image/4')
  self.assertTrue(all('fantasy' not in call.args[0] for call in search.call_args_list))
 def test_provider_failure_no_default(self):
  with patch.object(im,'_search',side_effect=im.requests.Timeout):
   self.assertIsNone(im.find_illustration('key',story='A dog runs.')['image_url'])
 def test_empty_or_unrelated_hits_no_default(self):
  with patch.object(im,'_search',return_value=[hit(1,'castle')]):
   self.assertEqual(im.find_illustration('key',story='A dog runs.')['status'],'no_match')
 def test_cache_24h_and_correct_provider_parameters(self):
  response=Mock();response.json.return_value={'hits':[hit(1)]}
  with patch.object(im.requests,'get',return_value=response) as get:
   self.assertEqual(im._search('football','secret'),im._search('football','secret'));self.assertEqual(get.call_count,1)
   p=get.call_args.kwargs['params'];self.assertEqual(p['safesearch'],'true');self.assertEqual(p['editors_choice'],'false');self.assertEqual(p['q'],'football')
 def test_url_validation(self):
  for u in ['http://cdn.pixabay.com/x','https://cdn.pixabay.com.evil.com/x','https://user:pass@pixabay.com/x','http://127.0.0.1/x','https://pixabay.com:bad/x']:
   self.assertFalse(im.safe_image_url(u))
 def test_server_download_and_cached_serving(self):
  response=Mock(status_code=200);response.iter_content.return_value=[b'\xff\xd8\xfftest'];response.close=Mock()
  with tempfile.TemporaryDirectory() as directory,patch.object(im,'CACHE_DIR',Path(directory)),patch.object(im.requests,'get',return_value=response) as get:
   p,mime=im._download(hit(1));self.assertEqual(p.read_bytes(),b'\xff\xd8\xfftest');self.assertEqual(mime,'image/jpeg');self.assertEqual(im.image_file(1,'key'),(p,mime));self.assertEqual(get.call_count,1)
 def test_invalid_image_or_redirect_rejected(self):
  for status,data in [(302,b'\xff\xd8\xffx'),(200,b'<html>oops</html>')]:
   response=Mock(status_code=status);response.iter_content.return_value=[data]
   with tempfile.TemporaryDirectory() as directory,patch.object(im,'CACHE_DIR',Path(directory)),patch.object(im.requests,'get',return_value=response):
    with self.assertRaises(ValueError):im._download(hit(1))
 def test_reject_collages_greetings_and_square_graphics(self):
  keys,scores=im.subjects('A dog ran.','Dog')
  bad=[hit(1,'dog heads breeds'),hit(2,'dog greeting card'),{**hit(3),'webformatWidth':640,'webformatHeight':640}]
  self.assertEqual(im.rank(bad,keys,scores,[]),[])
 def test_action_used_when_only_one_subject(self):
  with patch.object(im,'_search',return_value=[hit(4,'dog running')]) as search,patch.object(im,'_download'):
   im.find_illustration('key',story='A dog ran with another dog.')
   self.assertEqual(search.call_args.args[0],'dog running')
 def test_saved_id_rehydrates_after_restart(self):
  with patch.object(im,'_api',return_value=[hit(42)]) as api,patch.object(im,'_download',return_value=('file','image/jpeg')):
   self.assertEqual(im.image_file(42,'key'),('file','image/jpeg'));self.assertEqual(api.call_args.args[0],{'id':'42'})

if __name__=='__main__':unittest.main()
